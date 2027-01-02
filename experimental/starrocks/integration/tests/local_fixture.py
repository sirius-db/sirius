"""Synthetic single-edge records shared by decoder and socket tests."""

from contextlib import redirect_stderr, redirect_stdout
import io
import json
import os
from pathlib import Path
import tempfile
from uuid import UUID
from xml.sax.saxutils import quoteattr

from experimental.starrocks.integration.inspect_local import main
from experimental.starrocks.integration.local_evidence import decode_journal

Q, RX, TX = (str(UUID(int=i)) for i in (1, 2, 3))
COORD = "127.0.0.1:1234"


class LocalFixture:
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.run = Path(temp.name)
        self.manifest = dict(
            case="downstream-first",
            cn_count=1,
            local_gather=True,
            limits=[1],
            observer="fixture",
            watchdog=8,
            fe_ports={"rpc_port": 1234},
            cn_ports={"1": {"brpc-port": 9876}},
            scan_bytes=128,
        )
        self.dumps = self.run / "cn-01/fragments-1"
        self.dumps.mkdir(parents=True)
        (self.dumps.parent / "service.pid").write_text(str(os.getpid()))
        self.raw = self.run / "observer.raw"
        self.gates = self.run / "gates.log"
        self.events = self.run / "events.log"
        self.statement = self.run / "queries/test"
        self.statement.mkdir(parents=True)
        sql = (
            f"/*d6a:{self.run.name}:A*/ SELECT id, amount FROM FILES("
            f'"path"="file://{self.run}/data/rows*.parquet", "format"="parquet") WHERE id > 0'
        )
        self.save_result(self.statement, sql, [2, 1])
        (self.run / "oracle").mkdir()
        (self.run / "oracle/A.json").write_text("[[1],[2]]")
        self.verdict = self.run / "results.json"
        self.set_verdict("PASS")

    def set_verdict(self, status, **details):
        self.verdict.write_text(
            json.dumps(dict(case=self.manifest["case"], status=status, **details))
        )

    def client_error(self, stderr):
        (self.statement / "stderr.log").write_text(stderr)
        self.reason = f"mysql exited 1: {stderr}"
        self.set_verdict("FAIL", reason=self.reason)

    def journal_parts(self):
        raw = self.raw.read_bytes()
        return raw[: self.offset], raw[self.offset :]

    def set_reuse_offset(self, offset):
        path = self.run / "reuse.json"
        path.write_text(
            json.dumps(dict(json.loads(path.read_text()), reuse_offset=offset))
        )

    def save_result(self, directory, sql, rows, *, probe=False):
        setup = "SET single_node_exec_plan=true; " if probe else ""
        (directory / "query.sql").write_text(f"{setup}SET query_timeout=15;\n{sql}")
        (directory / "result.xml").write_text(
            f"<resultset statement={quoteattr(sql)}>"
            + "".join(f"<row><field>{n}</field></row>" for n in rows)
            + "</resultset>"
        )

    def start(self, **options):
        self.manifest.update(options)
        (self.run / "manifest.json").write_text(json.dumps(self.manifest))

    def gate(self, message):
        with self.gates.open("a") as log:
            print(
                "ack",
                message.split(),
                "after raw record",
                len(self.raw.read_text().splitlines()),
                file=log,
            )

    def snapshot(self, *, complete=False):
        trace, events = decode_journal(
            self.run,
            self.manifest,
            self.raw.read_text().splitlines(),
            self.gates.read_text().splitlines() if self.gates.exists() else [],
            expected_rows=2,
        )
        if complete:
            trace.validate(2)
        self.events.write_text("\n".join(events) + "\n")
        (self.run / "observations.json").write_text(
            json.dumps(dict(trace.summary(), journal_bytes=self.raw.stat().st_size))
        )

    def finish(self):
        self.snapshot(complete=True)

    def register(self, backend, *, coord=COORD, backend_num=None):
        member = TX if backend else RX
        if backend_num is None:
            backend_num = backend
        self.append(
            f"""rust t rpc {Q} {member} {backend+1} 0 1 single {backend_num} {coord}
rust t request {Q} {member} 2 {backend} {1-backend}
rust t registered {Q} {member} 2
"""
        )

    def append(self, records):
        with self.raw.open("a") as stream:
            stream.write(records)

    RESULT_SINK = """output_sink: Some(
  TDataSink {
    type_: TDataSinkType(1,),
    result_sink: Some(
      TResultSink {
        type_: Some(TResultSinkType(0,),),
        is_binary_row: Some(false,),
      },
    ),
  },
),
"""

    def scan_range(self, name, start=0, size=100):
        return f"""              TBrokerRangeDesc {{
                file_type: TFileType(1,),
                format_type: TFileFormatType(6,),
                columns_from_path: Some([],),
                compression_type: None,
                path: "file:{self.run}/data/{name}",
                start_offset: {start},
                size: {size},
                file_size: Some(100,),
              }},
"""

    def scan_plan(self, names):
        descs = "".join(self.scan_range(name) for name in names)
        metadata = "".join(
            f'"path": "file://{self.run}/data/{name}",\n' for name in names
        )
        return f"""TPlanNode {{
  node_id: 0,
  node_type: TPlanNodeType(17,),
  num_children: 0,
  limit: -1,
  conjuncts: Some(
    TExprNode {{
      num_children: 2,
    }},
  ),
  file_scan_node: Some(TFileScanNode {{}}),
}},
per_node_scan_ranges: {{
  0: [
    TScanRangeParams {{
      scan_range: TScanRange {{
        broker_scan_range: Some(
          TBrokerScanRange {{
            ranges: [
{descs}            ],
          }},
        ),
      }},
      empty: None,
      has_more: None,
    }},
  ],
}},
node_to_per_driver_seq_scan_ranges: Some({{}},),
{metadata}"""

    def deploy(self, backend, *, registered=False):
        rx = backend == 0
        member, worker, window = (RX, "root", 5) if rx else (TX, "source", 6)
        index = backend + 1
        text = f"""query_id: TUniqueId {{ hi: 0, lo: 1, }}
fragment_instance_id: TUniqueId {{ hi: 0, lo: {index+1}, }}
instances_number: Some(2, backend_num: Some({backend},
coord: Some(TNetworkAddress {{ hostname: "127.0.0.1", port: 1234,
"""
        if rx:
            text += (
                """TPlanNode {
  node_id: 7,
  node_type: TPlanNodeType(9,),
  num_children: 0,
  limit: -1,
  exchange_node: Some(
    TExchangeNode {
      sort_info: None,
      offset: Some(0,),
      partition_type: Some(TPartitionType(0,),),
    },
  ),
},
per_exch_num_senders: {7: 1,},
"""
                + self.RESULT_SINK
            )
        else:
            text += """fragment_instance_id: TUniqueId { hi: 0, lo: 2, }
output_sink: Some(
  TDataSink {
    type_: TDataSinkType(0,),
    stream_sink: Some(
      TDataStreamSink {
        dest_node_id: 7,
        output_partition: TDataPartition {
          type_: TPartitionType(0,),
        },
        is_merge: Some(false,),
        output_columns: None,
        limit: None,
      },
    ),
  },
),
per_exch_num_senders: {},
sender_id: Some(0,),
num_senders: Some(1,),
brpc_server: Some(TNetworkAddress { hostname: "127.0.0.1", port: 9876,
"""
            text += self.scan_plan([f"rows{i}.parquet" for i in range(4)])
        (self.dumps / f"fragment-{index:04}.txt").write_text(text)
        (self.dumps / f"plan-{index:04}.substrait").write_bytes(b"fixture")
        if not registered:
            self.register(backend)
        if not rx:
            self.gate(f"build {Q} {RX}")
            self.append(
                f"rust t build_gate {Q} {RX} true\nrust t route {Q} {TX} {RX} 7 0 1\n"
            )
        self.append(
            f"""rust t build {Q} {member} {backend} {backend} 1 {1-backend}
rust t built {Q} {member} Some({index})
"""
        )
        accepted = f"rust t accepted {Q} {member} 2 4\n"
        bind = f"cpp t bind {Q} 4 {backend} {worker}\n"
        opening = f"cpp t open {worker} {window} 1 {index} 1 runtime\n"
        reply = (
            f"rust t outcome {index} 0 []\n"
            f"rust t reply {Q} {member} {index} 0 1 0 127.0.0.1:4567 Some(1)\n"
        )
        if getattr(self, "queued", False):
            self.append(bind + accepted + opening + reply)
        else:
            self.append(accepted + bind + reply + opening)
        if rx:
            self.append("cpp t waiting 5\n")

    def capture(self, code=0, hold=False):
        self.start(hold_root_eos=hold)
        self.deploy(0)
        self.deploy(1)
        for seq in (0, 1):
            self.append(
                f"cpp t split_request scanner {seq} 128 1 1 {self.run}/data/rows0.parquet\n"
            )
            if seq:
                self.gate("scan")
                self.append("cpp t scan_gate true\n")
            batch = seq + 11
            self.append(
                f"""cpp t split_allowed scanner {seq}
cpp t generated 6 {batch} 1
cpp t publish {Q} 7 1 0 {seq} false {batch}
cpp t enqueued 5 1 {seq} {batch}
cpp t pulled 5 {batch}
cpp t collected 5 {batch} 1
"""
            )
        self.append(f"cpp t publish {Q} 7 1 0 0 true 0\ncpp t sender_done 6\n")
        if not hold:
            # A client can exit before the last report reaches the FE.
            (self.run / "clients-done").touch()
        self.reports((RX, TX), code)
        self.append(
            f"""cpp t drain {Q} 0 9 0 0 0 0 0 0 0 0 0 0 0 0
rust t finished {Q} true true
rust t retire {Q}
rust t fetch {Q} {RX} 4 false true
rust t fetch {Q} {RX} 4 true true
"""
        )
        if hold:
            self.gate(f"eos {RX}")
            self.append(f"rust t eos_gate {RX}\n")
        self.finish()
        self.add_probe()

    def reports(self, members, code, failure=None):
        for i, member in enumerate(members):
            if not failure:
                worker = "root" if member == RX else "source"
                self.append(f"cpp t end {worker}\nrust t joined {member}\n")
            for phase in ("decision", "sending", "sent", "response"):
                detail = f"{code} None" if phase == "response" else "-"
                n = int(phase != "decision")
                errors = [failure] if failure else []
                self.append(
                    f'rust t {phase} {Q} {member} 4 {i} {COORD} {i+1} {n} true {6 if failure else 0} "{detail}" {json.dumps(errors)}\n'
                )
            self.append(f"rust t settled {Q} {member} 4 {i+1}\n")

    def disconnect(self, gate):
        self.snapshot()
        message = ["scan"] if gate == "scan" else ["build", Q, RX]
        with self.gates.open("a") as log:
            print("injected disconnect", message, file=log)
        if gate == "scan":
            self.append("cpp t scan_gate false\n")
        else:
            self.append(f"rust t build_gate {Q} {RX} false\n")

    def auxiliary_records(self):
        q, m = str(UUID(int=6)), str(UUID(int=7))
        prefix = f"""rust t rpc {q} {m} 9 0 1 single 0 127.0.0.1:1234
rust t request {q} {m} 1 0 0
rust t registered {q} {m} 1
"""
        rejection = f"""rust t build {q} {m} 0 0 1 0
rust t rejected {m} 7 6 ["unsupported plan node TPlanNodeType(19) at node 0: plan node is outside the v1 StarRocks slice"]
"""
        delivery = f"""rust t outcome 9 6 ["unsupported plan node TPlanNodeType(19) at node 0: plan node is outside the v1 StarRocks slice"]
rust t reply {q} {m} 9 0 1 6 127.0.0.1:4567 Some(9)
"""
        cleanup = f"""rust t cancel {q}
rust t finished {q} false true
rust t retire {q}
"""
        return prefix, rejection, delivery, cleanup

    def peer_cancellation(self, members):
        raw = self.raw.read_text()
        changed = "".join(
            (
                line.replace("true 6 ", "true 1 ").replace('["', '["peer failed: ', 1)
                if "true 6 " in line and line.split()[4] in members
                else line
            )
            for line in raw.splitlines(keepends=True)
        )
        self.assertNotEqual(changed, raw)
        self.raw.write_text(changed)
        offset = self.offset + len(changed.encode()) - len(raw.encode())
        self.set_reuse_offset(offset)
        return offset

    def fail_scan(self):
        self.deploy(0)
        self.deploy(1)
        self.append(
            f"""cpp t split_request scanner 0 128 1 1 {self.run}/data/rows0.parquet
cpp t split_allowed scanner 0
cpp t split_request scanner 1 128 1 1 {self.run}/data/rows0.parquet
"""
        )
        self.disconnect("scan")
        failure = "sirius engine error: observer aborted Parquet gate"
        offset = self.raw.stat().st_size
        self.abort_cleanup((RX, TX), failure)
        return failure, offset

    def fail_build(self):
        self.deploy(0)
        self.register(1)
        self.disconnect("build")
        marker = "observer aborted build gate"
        self.append(
            f"""rust t rejected {TX} 4 6 ["{marker}"]
rust t outcome 2 6 ["{marker}"]
rust t reply {Q} {TX} 2 0 1 6 127.0.0.1:4567 Some(2)
"""
        )
        self.abort_cleanup((RX,), marker)
        return marker

    def abort_cleanup(self, members, failure):
        (self.statement / "result.xml").write_bytes(b"")
        self.client_error(f"ERROR 1064 (HY000): {failure}\n")
        self.append(f"rust t cancel {Q}\n")
        self.reports(members, 31, failure)
        self.append(
            f"""cpp t drain {Q} 0 9 0 0 0 0 0 0 0 0 0 0 0 0
rust t finished {Q} false true
rust t retire {Q}
"""
        )
        self.add_probe()

    def replay(self, *args, rc=0, reason=""):
        log = io.StringIO()
        with redirect_stderr(log), redirect_stdout(log):
            result = main([*args, str(self.run)])
        self.assertEqual(result, rc, log.getvalue())
        self.assertIn(reason, log.getvalue())

    def add_probe(self):
        self.offset = self.raw.stat().st_size
        query, member = str(UUID(int=4)), str(UUID(int=5))
        (self.dumps / "fragment-0003.txt").write_text(
            f"""query_id: TUniqueId {{ hi: 0, lo: 4, }}
fragment_instance_id: TUniqueId {{ hi: 0, lo: 5, }}
instances_number: Some(1, backend_num: Some(0,
coord: Some(TNetworkAddress {{ hostname: "127.0.0.1", port: 1234,
per_exch_num_senders: {{}},
{self.RESULT_SINK}{self.scan_plan(["probe.parquet"])}"""
        )
        (self.dumps / "plan-0003.substrait").write_bytes(b"fixture")
        self.append(
            f"""rust t rpc {query} {member} 3 0 1 single 0 {COORD}
rust t request {query} {member} 1 1 0
rust t registered {query} {member} 1
rust t build {query} {member} 0 0 1 0
rust t built {query} {member} Some(3)
rust t accepted {query} {member} 1 5
cpp t bind {query} 5 0 probe
rust t outcome 3 0 []
rust t reply {query} {member} 3 0 1 0 127.0.0.1:4567 Some(3)
cpp t open probe 7 1 1 1 runtime
cpp t collected 7 14 3
cpp t end probe
rust t joined {member}
rust t decision {query} {member} 5 0 {COORD} 3 0 true 0 "-" []
rust t sending {query} {member} 5 0 {COORD} 3 1 true 0 "-" []
rust t sent {query} {member} 5 0 {COORD} 3 1 true 0 "-" []
rust t response {query} {member} 5 0 {COORD} 3 1 true 0 "0 None" []
rust t settled {query} {member} 5 3
rust t finished {query} true true
rust t retire {query}
rust t fetch {query} {member} 5 false true
rust t fetch {query} {member} 5 true true
"""
        )
        directory = self.run / "queries/probe"
        directory.mkdir()
        sql = f'SELECT id FROM FILES("path"="file://{self.run}/data/probe.parquet", "format"="parquet")'
        self.save_result(directory, sql, [9, 9, 8], probe=True)
        (self.run / "reuse.json").write_text(
            json.dumps(
                dict(
                    status="PASS",
                    pid=os.getpid(),
                    reuse_offset=self.offset,
                    expected=[[9], [9], [8]],
                    actual=[["9"], ["9"], ["8"]],
                )
            )
        )
