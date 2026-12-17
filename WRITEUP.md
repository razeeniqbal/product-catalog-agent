# Write-up: Product Catalog Research Agent

## 1. How my scoring works

I search in two ways at the same time, then join them into one score.

- **Keyword search** checks if the words match. It is good for codes and names. `wd40` finds `WD-40` because I split letters and numbers first. Rare words count more than common words.
- **Meaning search** checks if the idea is similar, using a small local embedding model (MiniLM). It is good when the words are different. "Hard hat" finds "Safety Helmet".

I use both because each one covers what the other one misses.

```
score = 0.5 × meaning + 0.5 × keyword
      + 0.5 if the customer typed the exact code, or 0.3 if the exact name
      + 0.1 if both searches found the product
```

I kept the weights at half and half. I tried other values, and any meaning weight from 0.2 to 0.6 gave the same eval result, so 0.5 is a safe place. An exact code gets more than an exact name because a code should point to one product only.

A product is picked automatically only if it passes all three checks:

1. The score is at least **0.75**.
2. It is ahead of second place by at least **0.15**. Two products can both score high. For "hex bolt m12" the top two get 0.98 and 0.97, so the agent should ask.
3. Every number the customer typed is on the product. I added this because "safety boots size 9" was picking size 7.

**The trade-off.** I would rather ask one extra question than add the wrong product. An extra question takes a few seconds, but a wrong product means a wrong order. The downside is that "hard hat" always asks, even when the first result is right, because no words match and the score is only about 0.2.

**When auto-select goes wrong.** "MCB 63A" picks P-0023 because the name is an exact match, but the customer may want the Curve C version. Also, I only check numbers, so a wrong colour or material is not caught.

## 2. What I checked in CatalogService

I did not trust the docstrings. I read the code, called each method, and compared the result with what the docstring says. The checks are in `tests/test_catalog_service.py`.

- **The category filter does nothing.** Searching "pvc" in Plumbing still returns cables, and even a fake category gives the same rows. The code filters a list, then searches everything anyway. I do the filter in my own search.
- **Returned products are the real records, not copies.** If one tool changes a row, the catalog changes for everyone. My tools always make a new copy.
- **Old-style paging never ends.** After the last page it keeps giving the last page again, so a loop would run forever. The default strict mode is fine.
- **`search_async` is not really async.** It still blocks while it works. My own async tool runs the heavy part in a separate thread.

The data has problems too. P-0055 has its name and code swapped. P-0011 has a space after its code, and P-0024 uses a different dash character. P-0030 and P-0031 have the same code except for capital letters. TORQMAX is the name of one product and the code of another. "Electrical" and "Electricals" are two categories, so I treat them as one. Two products have no price, so the total leaves them out and says so.

P-0061 has a very long description that breaks the 2,000-character limit. I remove the repeated sentences first, then cut from the end. I made sure the safety warning "do not use as a throttling device" stays.

## 3. My eval numbers

I made one change: I lowered the minimum meaning score from 0.30 to 0.15. I wanted to fix the two queries that found nothing.

| | Top-1 | Failing queries |
|---|---|---|
| Before (0.30) | 18/20 | rust loosener can, dynabolt |
| After (0.15) | 18/20 | disposable hand protection, dynabolt |

The total is the same, but the result is worse. One query was fixed only by luck, because "can" is inside the word "lubri**can**t". Another query broke. I also tried ten things the shop does not sell, like pizza and laptop. Before, 1 of 10 returned products. After, 9 of 10 did.

So I did not keep the change. Saying "no results" is better than showing wrong products. For comparison, the kit's own keyword search gets 10/20.

I tuned and tested on the same 20 queries, so 18/20 may be a bit too good. New queries could score lower.

## 4. What stops an invented product_id?

`add_to_shortlist` checks two things. The ID must exist in the catalog, and it must be one that search auto-selected or that the agent looked up with `get_product_details` in this conversation. The second check matters because an invented ID like P-0007 can be a real product by accident. If a check fails, nothing is added and the agent gets a clear error.

**It is not perfect. These can still get through:**

- The agent can guess a real ID, look it up first, and then add it.
- The customer can choose number 3, and the agent can add number 2 by mistake.
- Nothing checks that the quantity is the same as what the customer said.

I also learned that a prompt alone is not enough. I told the model to show the tool's question exactly, but in live runs it showed only two of the five choices and added its own questions. So now the code shows the question and all the choices, and the model is skipped for that reply. One rule is still only in the prompt: search first before asking anything.

## 5. One thing I would improve

I would add other names for products, for example "dynabolt" for sleeve anchor. Both failing queries have this problem: the customer uses a word the catalog does not have, and changing the weights will not fix it. I would collect the names from real searches that failed, then test with new queries.
