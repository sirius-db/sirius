# Troubleshooting

The first statement does not return, or a worker is gone. Start with the gateway's own view of the
cluster, then read the log of the worker it names.

Look first at `FROM sirius_gateway_status();`, then at the worker's `worker.log` and `register.log`.

| Symptom | Cause and fix |
|----|----|
| `FAIL no Sirius build at ...` | Run `pixi run build-distributed` on that machine |
| `FAIL no ~/.sirius/gateways/<cluster>/gateway.conf` | Start the gateway on a host that shares `$HOME`, with the same cluster name; or pass `--gateway`, `--token-file` and `--fingerprint` |
| `the gateway starts once N workers are registered (sirius_gateway_min_workers); M are` | Fewer workers registered within `join_wait`. A worker that dies at start (usually the config) shows as `worker exited`: read its `worker.log` |
| `worker N failed its session setup` | Usually the exchange: the workers could not connect to each other. Check the exchange ports and the UCX settings |
| `Endpoint timeout` in a worker's log | UCX picked a port the workers cannot connect through. Keep the default `ucx.tls` and `ucx.net_devices`, or name ports that reach every node |
| A peer is not on `NIXL over the NVLink fabric` | No IMEX channel (the daemon that NVLink between nodes goes through), or different NVLink domains. If the path line is right but a worker warns that a write ran below 150 GB/s, UCX did not take `cuda_ipc`: check `ucx.tls` |
| `gateway <cluster> already runs`; ports in use | A gateway or worker of an earlier run, or another user's. Stop yours, or use another cluster name and other ports |
| The first statement replays views of an earlier run | The gateway kept its DDL log: remove `~/.sirius/gateways/<cluster>/` before the run |
| Workers killed in the middle of a query | The workers of the machine together ask for more host memory than it has: set `memory.host.capacity_bytes` to about 0.6 × RAM / workers |
| Q3 or Q18 differ from the reference | A tie at the `LIMIT`, when the differing rows have the order-column values of the last row |
| `unrecognized configuration parameter "sirius_exchange_peers"` in a worker's log | That worker runs a released Sirius, which has no distributed settings. Build from source with `pixi run build-distributed` |
| A read fails with the coordinator on and runs with it off | Narrow it with the steps of `distributed-gateway.md`, "Finding the feature that fails"; `FROM sirius_gateway_queries()` shows what the failing run did |

Source: [`distributed-quickstart.md`](https://github.com/sirius-db/sirius/blob/main/docs/super-sirius/distributed-quickstart.md), "Troubleshooting" and "When it goes wrong"
