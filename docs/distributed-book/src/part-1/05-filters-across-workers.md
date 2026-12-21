# Filters across workers

TPC-H Q12 needs only the orders that have a late line item sent by mail or by ship. A filter built
from the `lineitem` side of the join lets the `orders` scan skip most of its rows before they move.
Across workers that filter needs one more step.

On one GPU, a join builds a filter from its build side and the other side's scan uses it to skip
rows. After a hash exchange a worker's build holds only its share of the keys. A filter made from
that share alone would drop rows that another worker's build matches. So in distributed mode every
worker:

1. builds a Bloom filter of one size for each key, from the plan's build estimate (2<sup>16</sup>
    to 2<sup>30</sup> keys) within the Bloom budget, which is 4 × `scan_task_batch_size`;
2. shares it with every worker (an all-gather);
3. ORs the others' filters into its own, and only then publishes it to the scan.

- If any worker's contribution is missing or does not fit (a worker sent none, a header differs, a
  worker missed the 2-minute wait), that key publishes no filter.
- A join whose build side was broadcast already holds the whole build and publishes as on one GPU.
- Filters are optional and the join decides. A missing filter costs speed, never correctness.
- IN-lists and zone maps are not published in distributed mode. A join that hashes both sides with
  an estimated build under 2<sup>14</sup> rows, and a right semi or anti join, publish nothing.
- In TPC-H Q12 at SF1000 the merged filter keeps 2.0% of `orders` before its exchange.

Source: [`distributed-sirius.md`](https://github.com/sirius-db/sirius/blob/main/docs/super-sirius/distributed-sirius.md), "Dynamic filters across workers"
