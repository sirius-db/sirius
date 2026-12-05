//! Exchange mode: every data edge between fragment instances is an edge on the engine's exchange.
//!
//! A CN started with `--exchange-peers` and `--brpc-peers` is one worker of a fixed world of
//! engines. A fragment's stream sink then sends straight to the workers of its destinations, and
//! its exchange nodes read what the senders' workers send: the CN moves no rows itself. The two
//! ends of an edge find each other by the query's number ([`exchange_query_number`]) and the
//! receiving `EXCHANGE_NODE` id, so a worker can hold one receiver and one sender of an exchange
//! at most: one instance of a fragment per CN.

use std::collections::{HashMap, HashSet};
use std::sync::Mutex;

use starrocks_thrift::types::TNetworkAddress;

use crate::ComputeNodeConfig;
use crate::compute_node_service::brpc_address;
use crate::fragment_executor::ExchangeEdges;
use crate::result_store::FragmentInstanceId;

/// The world of engines a CN in exchange mode is a worker of.
#[derive(Debug, PartialEq, Eq)]
pub struct ExchangeWorld {
    /// Every worker's engine exchange listener as `host:port`, in worker order.
    peers: Vec<String>,
    /// This CN's worker.
    worker: u32,
    /// The worker of the CN advertising each brpc address, which is how the FE names a destination.
    workers: HashMap<TNetworkAddress, u32>,
}

impl ExchangeWorld {
    /// The world `--exchange-peers` and `--brpc-peers` describe, or `None` when neither was
    /// given. Both list every CN in worker order; this CN's worker is where the brpc address `node`
    /// advertises is in `brpc_peers`.
    pub fn from_flags(
        exchange_peers: &[String],
        brpc_peers: &[String],
        node: &ComputeNodeConfig,
    ) -> Result<Option<Self>, String> {
        if exchange_peers.is_empty() && brpc_peers.is_empty() {
            return Ok(None);
        }
        if exchange_peers.is_empty() || brpc_peers.is_empty() {
            return Err(
                "--exchange-peers and --brpc-peers go together: give both, or neither".to_string(),
            );
        }
        if exchange_peers.len() != brpc_peers.len() {
            return Err(format!(
                "--exchange-peers lists {} engines and --brpc-peers {} CNs: both must list every \
                 CN, in the same order",
                exchange_peers.len(),
                brpc_peers.len()
            ));
        }
        let mut workers = HashMap::with_capacity(brpc_peers.len());
        for (worker, peer) in brpc_peers.iter().enumerate() {
            let address = peer
                .rsplit_once(':')
                .and_then(|(host, port)| Some(brpc_address(host, port.parse().ok()?)))
                .ok_or_else(|| format!("--brpc-peers entry '{peer}' is not host:port"))?;
            if workers.insert(address, worker as u32).is_some() {
                return Err(format!(
                    "--brpc-peers lists '{peer}' twice (by resolved address)"
                ));
            }
        }
        let own = brpc_address(node.advertise_host.as_str(), node.brpc_port);
        let worker = *workers.get(&own).ok_or_else(|| {
            format!(
                "this CN's brpc address {}:{} is not in --brpc-peers ({})",
                own.hostname,
                own.port,
                brpc_peers.join(",")
            )
        })?;
        Ok(Some(Self {
            peers: exchange_peers.to_vec(),
            worker,
            workers,
        }))
    }

    /// Every worker's engine exchange listener as `host:port`, in worker order.
    pub fn peers(&self) -> &[String] {
        &self.peers
    }

    /// This CN's worker.
    pub fn worker(&self) -> u32 {
        self.worker
    }

    /// The worker of the CN advertising brpc `address`, if it is one of the world's.
    pub(crate) fn worker_of(&self, address: &TNetworkAddress) -> Option<u32> {
        self.workers.get(address).copied()
    }
}

/// The engine's number for `query` (any instance id of it), which names the query's streams on
/// the exchange: the same on every CN, from 1 to 2^44 - 1. Only the id's `hi` half goes in,
/// because that is the half a query shares with its instances.
pub(crate) fn exchange_query_number(query: FragmentInstanceId) -> u64 {
    const BITS: u32 = 44;
    let hi = query.query_hi();
    match (hi ^ (hi >> BITS)) & ((1 << BITS) - 1) {
        0 => 1,
        number => number,
    }
}

/// One end of an exchange, as a fragment on this CN holds it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
enum ExchangeEnd {
    Receiver(i32),
    Sender(i32),
}

#[derive(Debug, Default)]
struct QueryEdges {
    held: HashSet<ExchangeEnd>,
    /// Fragments accepted and not finished.
    running: usize,
}

/// The queries with fragments on the engine's exchange here, by
/// [`FragmentInstanceId::query_hi`]. The engine is owed one `end_exchange_query` for each.
#[derive(Debug, Default)]
pub(crate) struct ExchangeQueries(Mutex<HashMap<u64, QueryEdges>>);

impl ExchangeQueries {
    /// Accepts a fragment of `query` with `edges`, which then counts as running until
    /// [`finished`](Self::finished). Refused when a fragment accepted before holds one of its
    /// ends: the exchange addresses workers, so a second instance of a fragment here would share
    /// its streams with the first.
    pub(crate) fn accept(
        &self,
        query: FragmentInstanceId,
        edges: &ExchangeEdges,
    ) -> Result<(), String> {
        let ends: Vec<ExchangeEnd> = edges
            .inputs
            .iter()
            .map(|(node_id, _)| ExchangeEnd::Receiver(*node_id))
            .chain(
                edges
                    .output
                    .iter()
                    .map(|output| ExchangeEnd::Sender(output.node_id)),
            )
            .collect();
        let mut queries = self.lock();
        let query_edges = queries.entry(query.query_hi()).or_default();
        if let Some(end) = ends.iter().find(|end| query_edges.held.contains(end)) {
            let (role, node_id) = match end {
                ExchangeEnd::Receiver(node_id) => ("reads", node_id),
                ExchangeEnd::Sender(node_id) => ("sends to", node_id),
            };
            return Err(format!(
                "this CN already runs an instance of the fragment that {role} exchange {node_id} \
                 of query {query}, and in exchange mode a CN runs one instance of a fragment"
            ));
        }
        query_edges.held.extend(ends);
        query_edges.running += 1;
        Ok(())
    }

    /// A fragment of `query` accepted here finished, however it ended.
    pub(crate) fn finished(&self, query: FragmentInstanceId) {
        if let Some(edges) = self.lock().get_mut(&query.query_hi()) {
            edges.running = edges.running.saturating_sub(1);
        }
    }

    /// Whether a fragment of `query` accepted here has not finished.
    pub(crate) fn running(&self, query: FragmentInstanceId) -> bool {
        self.lock()
            .get(&query.query_hi())
            .is_some_and(|edges| edges.running > 0)
    }

    /// Forgets `query`, which is over on this CN. Returns whether it had fragments on the
    /// exchange here and had not ended yet: the engine is then owed its end.
    pub(crate) fn end(&self, query: FragmentInstanceId) -> bool {
        self.lock().remove(&query.query_hi()).is_some()
    }

    fn lock(&self) -> std::sync::MutexGuard<'_, HashMap<u64, QueryEdges>> {
        self.0
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }
}

/// What a CN in exchange mode keeps: its world, and its queries on the exchange.
#[derive(Debug)]
pub(crate) struct ExchangeMode {
    pub(crate) world: ExchangeWorld,
    pub(crate) queries: ExchangeQueries,
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Host;
    use crate::fragment_executor::{ExchangeOutput, ExchangeRouting};

    fn node(host: &str, brpc_port: u16) -> ComputeNodeConfig {
        ComputeNodeConfig {
            advertise_host: Host::new(host).unwrap(),
            brpc_port,
            ..ComputeNodeConfig::default()
        }
    }

    fn list(peers: &str) -> Vec<String> {
        peers.split(',').map(str::to_string).collect()
    }

    const EXCHANGE_PEERS: &str = "127.0.0.1:7000,127.0.0.1:7001,127.0.0.1:7002";
    const BRPC_PEERS: &str = "127.0.0.1:8060,127.0.0.1:8160,localhost:8260";

    #[test]
    fn a_cns_worker_is_where_its_brpc_address_is_in_the_peers() {
        let world = |host, port| {
            ExchangeWorld::from_flags(&list(EXCHANGE_PEERS), &list(BRPC_PEERS), &node(host, port))
                .unwrap()
                .expect("both flags start exchange mode")
        };
        assert_eq!(world("127.0.0.1", 8060).worker(), 0);
        assert_eq!(world("127.0.0.1", 8160).worker(), 1);
        let last = world("127.0.0.1", 8260);
        assert_eq!(
            last.worker(),
            2,
            "a peer's host name is resolved like this CN's"
        );
        assert_eq!(last.peers(), list(EXCHANGE_PEERS));
        // The FE names a destination by IP.
        let worker_of = |port| last.worker_of(&TNetworkAddress::new("127.0.0.1".to_string(), port));
        assert_eq!(
            [worker_of(8060), worker_of(8160), worker_of(8260)],
            [Some(0), Some(1), Some(2)]
        );
        assert_eq!(worker_of(8360), None);
    }

    #[test]
    fn no_peers_is_not_exchange_mode() {
        assert_eq!(
            ExchangeWorld::from_flags(&[], &[], &node("127.0.0.1", 8060)),
            Ok(None)
        );
    }

    #[test]
    fn half_given_mismatched_and_malformed_peers_fail() {
        let own = node("127.0.0.1", 8060);
        let error = |exchange: &[String], brpc: &[String]| {
            ExchangeWorld::from_flags(exchange, brpc, &own).unwrap_err()
        };
        let together = "--exchange-peers and --brpc-peers go together";
        assert!(error(&list(EXCHANGE_PEERS), &[]).contains(together));
        assert!(error(&[], &list(BRPC_PEERS)).contains(together));
        let mismatched = error(&list("127.0.0.1:7000,127.0.0.1:7001"), &list(BRPC_PEERS));
        assert!(
            mismatched.contains("--exchange-peers lists 2 engines and --brpc-peers 3 CNs"),
            "{mismatched}"
        );
        let malformed = error(&list("127.0.0.1:7000"), &list("127.0.0.1"));
        assert!(
            malformed.contains("'127.0.0.1' is not host:port"),
            "{malformed}"
        );
        let duplicated = error(
            &list("127.0.0.1:7000,127.0.0.1:7001"),
            &list("127.0.0.1:8060,localhost:8060"),
        );
        assert!(
            duplicated.contains("lists 'localhost:8060' twice"),
            "{duplicated}"
        );
    }

    #[test]
    fn a_cn_missing_from_the_brpc_peers_fails() {
        let error = ExchangeWorld::from_flags(
            &list(EXCHANGE_PEERS),
            &list(BRPC_PEERS),
            &node("127.0.0.1", 8360),
        )
        .unwrap_err();
        assert!(
            error.contains("this CN's brpc address 127.0.0.1:8360 is not in --brpc-peers"),
            "{error}"
        );
    }

    #[test]
    fn a_querys_number_is_the_same_for_all_its_instances_nonzero_and_44_bits() {
        let number = |hi: u64, lo: i64| {
            exchange_query_number(FragmentInstanceId::from_halves(hi as i64, lo))
        };
        let hi = 0x01a2_33c9_b718_7221;
        assert_eq!(
            number(hi, 0x6a),
            number(hi, 0x70),
            "instance ids differ only in lo"
        );
        assert_ne!(number(hi, 0), number(hi + 1, 0));
        // Every one of these folds to 0: the top 20 bits cancel the low 20.
        for zero in [0, (1 << 44) | 1, (0xf_ffff << 44) | 0xf_ffff] {
            assert_eq!(number(zero, 5), 1, "{zero:#x}");
        }
        for hi in [1, u64::MAX, 1 << 63, 0xdead_beef_0bad_f00d, hi] {
            let number = number(hi, 0);
            assert!((1..1 << 44).contains(&number), "{hi:#x} -> {number:#x}");
        }
    }

    fn edges(inputs: &[i32], output: Option<i32>) -> ExchangeEdges {
        ExchangeEdges {
            query: 1,
            inputs: inputs.iter().map(|node_id| (*node_id, 2)).collect(),
            output: output.map(|node_id| ExchangeOutput {
                node_id,
                routing: ExchangeRouting::Gather,
                target_workers: vec![0],
            }),
        }
    }

    #[test]
    fn a_query_holds_each_exchange_end_once_until_it_ends() {
        let queries = ExchangeQueries::default();
        let query = FragmentInstanceId::from_halves(7, 0);
        let instance = |n| FragmentInstanceId::from_halves(7, n);
        queries.accept(instance(1), &edges(&[], Some(2))).unwrap();
        // The merge both reads exchange 2 and sends to exchange 4.
        queries.accept(instance(2), &edges(&[2], Some(4))).unwrap();
        let second_sender = queries
            .accept(instance(3), &edges(&[], Some(2)))
            .unwrap_err();
        assert!(
            second_sender.contains("sends to exchange 2"),
            "{second_sender}"
        );
        let second_receiver = queries.accept(instance(4), &edges(&[2], None)).unwrap_err();
        assert!(
            second_receiver.contains("reads exchange 2"),
            "{second_receiver}"
        );
        // Another query's exchange 2 is another exchange.
        let other = FragmentInstanceId::from_halves(8, 0);
        queries.accept(other, &edges(&[2], None)).unwrap();

        assert!(queries.running(query));
        queries.finished(instance(1));
        assert!(queries.running(query), "the merge still runs");
        queries.finished(instance(2));
        assert!(!queries.running(query));

        assert!(queries.end(query), "the engine is owed the query's end");
        assert!(!queries.end(query), "once");
        assert!(queries.end(other));
        assert!(
            !queries.end(FragmentInstanceId::from_halves(9, 0)),
            "never here"
        );
    }
}
