# Benchmark UCX SRD over EFA

Place instances in the same Availability Zone and VPC for inter-node EFA tests.
https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/efa.html

Attach the same dedicated security group to every EFA interface used by the benchmark. Allow all
inbound traffic from the group itself and all outbound traffic to that same group. Verify both
self-referencing rules on the attached group before the first exchange, including single-instance
tests. The outbound rule must reference the group ID even when the group already allows outbound
traffic to IPv4 CIDRs.
https://docs.aws.amazon.com/AWSEC2/latest/UserGuide/create-efa.html

On first boot, run the network tuning playbook from cuCascade commit
`8caeb5f2eee4fb0213f418c5c0b9c1ba0f50fea1` before starting any benchmark.
https://github.com/NVIDIA/cuCascade/commit/8caeb5f2eee4fb0213f418c5c0b9c1ba0f50fea1

On each instance, check the EFA devices with `rdma link show` and confirm that `ucx_info -d`
lists the `srd` transport. Keep `exchange.host_staging: auto` and configure
`sirius.distributed.ucx` in the gateway and worker YAML.

```yaml
ucx:
  tls: srd,sm,self,cuda_copy,cuda_ipc
  net_devices: all
```

The launchers accept the same values as `UCX_TLS` and `UCX_NET_DEVICES`. Apply the
same transport profile to every worker, including standalone exchange bandwidth tests.

Use the default TCP profile for the baseline. Run Q1–Q22 with the same GPU count,
dataset, query text, and worker settings for each profile. Check the worker route
logs for direct NIXL writes to remote ranks. In a diagnostic run, `UCX_PROTO_INFO=y`
shows the UCX protocols selected for transfers. Compare EFA hardware counters before
and after the run to verify SRD traffic. For exchange bandwidth, measure one GPU pair
one way first, then bidirectional pairs and all-to-all with the same rings and ranks.
