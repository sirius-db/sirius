# Settings of the one-node d-Sirius TPC-H run, read by run_tpch.sh.
# Export the values marked EDIT before you call the scripts, or edit them in your copy.

# EDIT: the TPC-H Parquet dataset of the scale you run, one subfolder per table, on a file system the
# compute nodes mount. The scale argument of run_tpch.sh sets the scale factor, timeout and config,
# so DATA must be the dataset of that scale.
DATA=${DATA:-}

# EDIT: the expected answers of that dataset, q01.parquet to q22.parquet, made with the standard TPC-H
# parameters. Every answer of the run is compared with them, on the node.
REF=${REF:-}

# EDIT: your Sirius checkout. On /scratch: the compute nodes build it and run it from there.
CHECKOUT=${CHECKOUT:-}

# EDIT: spill folder root on /scratch, writable by you. Each run gets its own subfolder; the job creates it.
# Q9 and Q13 write hundreds of GB at SF100000 on one node.
SPILL_ROOT=${SPILL_ROOT:-}

# Run folders, logs and the progress file. Has to be under $HOME: the head node does not mount /scratch.
OUT_ROOT=${OUT_ROOT:-$HOME/d-sirius-tpch-runs}

# Optional: a folder on /scratch for the Parquet answers; the compute node creates it.
# Empty: they go under OUT_ROOT/<run name>/full. Set it if your $HOME has a quota.
ANSWERS_ROOT=${ANSWERS_ROOT:-}

# Branch name written into the reports (a label; the checkout is used as it is).
BRANCH=${BRANCH:-main}

# Optional: the commit the checkout has to be at (full hash or a prefix). The run stops if the checkout is elsewhere.
COMMIT=${COMMIT:-}

# Optional: a folder on /scratch for the pixi and rattler caches (default: each tool's own folder under $HOME).
CACHE_ROOT=${CACHE_ROOT:-}

# Optional: a folder with bin/pixi (aarch64, 0.84.2 or newer) when ~/.pixi/bin/pixi is missing or older.
# scripts/sirius_slurm.sbatch and the harness put it first on PATH.
PIXI_HOME=${PIXI_HOME:-}

# The cluster: the Slurm partition of the GB200 nodes, the network device UCX sends over between
# the ranks, and the InfiniBand devices the node check reports.
PARTITION=${PARTITION:-nvidia-part}
NET_DEVICE=${NET_DEVICE:-bond0}
IB_DEVICES=${IB_DEVICES:-mlx5_0 mlx5_1 mlx5_4 mlx5_5}

# slurm: each session is a Slurm job on a healthy idle node of PARTITION. local: the sessions run on
# this machine, for a run inside a Slurm job that already holds the node.
LAUNCHER=${LAUNCHER:-slurm}
