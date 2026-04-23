# Distributed Key-Value Store

A distributed key-value store built from first principles: Raft consensus for leader election and log replication, consistent hashing for data partitioning, multi-replica replication with configurable consistency levels, and linearizable reads. Built in Python with simulated network communication, allowing you to observe leader elections, log commits, hash ring rebalancing, and consistency guarantees in action. Demonstrates the core building blocks of systems like etcd, DynamoDB, and Redis Cluster — and why distributed consensus is one of the hardest problems in computer science.

## Theory & Background

### Why Is This Hard?

A single-node key-value store is trivial — it's just a hash map. The difficulty begins when you need the data to survive machine failures, scale beyond one machine's capacity, and remain consistent when multiple clients read and write concurrently. These three requirements (durability, scalability, consistency) create fundamental tensions described by the **CAP theorem**:

In the presence of a network partition, a distributed system must choose between **consistency** (every read returns the most recent write) and **availability** (every request receives a response). You cannot have both. Real systems make nuanced tradeoffs along this spectrum — strong consistency with reduced availability (etcd, Spanner), eventual consistency with high availability (DynamoDB, Cassandra), or tunable consistency per operation (CockroachDB).

### Raft Consensus

Raft is a consensus algorithm that ensures a cluster of nodes agrees on a sequence of operations, even if some nodes crash. It's designed to be understandable (unlike Paxos) while providing the same safety guarantees. Raft decomposes consensus into three sub-problems: **leader election**, **log replication**, and **safety**.

**Leader election**: One node is the leader; all others are followers. The leader handles all client requests and replicates them to followers. If the leader crashes, followers detect the absence of heartbeats and start an election. A candidate requests votes from other nodes and becomes leader if it receives a majority:

```math
\text{elected} \iff \text{votes received} > \lfloor N/2 \rfloor
```

where $N$ is the cluster size. With $N = 5$, a candidate needs 3 votes (including its own). Elections use **randomized timeouts** to avoid split votes — each node waits a random duration before starting an election, making it unlikely that two nodes start simultaneously.

**Log replication**: The leader appends client operations to its log and sends `AppendEntries` RPCs to followers. An entry is **committed** when a majority of nodes have written it to their logs:

```math
\text{committed}(e) \iff |\{n : e \in \text{log}(n)\}| > \lfloor N/2 \rfloor
```

Once committed, the entry is applied to the state machine (the key-value store) and the result is returned to the client. Committed entries are guaranteed to survive any single-node failure.

**Term numbers** provide a logical clock. Each election increments the term. A node rejects any message with a stale term, ensuring that at most one leader exists per term:

```math
\text{term}(t) : \text{at most one leader in term } t
```

The safety property guarantees that if a log entry is committed in a given term, it will be present in the logs of all future leaders. This is enforced by the **election restriction** — a candidate cannot win an election unless its log is at least as up-to-date as a majority of nodes.

### Consistent Hashing

To scale beyond one machine, data must be **partitioned** across multiple nodes. Consistent hashing maps both keys and nodes onto a circular hash space $[0, 2^{m})$. A key is assigned to the first node whose hash position is clockwise from the key's hash position:

```math
\text{node}(k) = \min_{n \in \text{nodes}} \{ h(n) : h(n) \geq h(k) \pmod{2^m} \}
```

where $h$ is a hash function (e.g., SHA-256 truncated to $m$ bits).

The key advantage over simple modular hashing ($\text{node} = h(k) \mod N$) is that adding or removing a node only moves $\approx K/N$ keys (where $K$ is the total number of keys), rather than reshuffling nearly all keys.

**Virtual nodes** improve load balance. Instead of one position per physical node, each node gets $V$ positions (virtual nodes) on the ring:

```math
\text{positions}(n) = \{h(n \| 0), h(n \| 1), \ldots, h(n \| V-1)\}
```

With $V = 150$, the standard deviation of load per node drops from $O(1/\sqrt{N})$ to $O(1/\sqrt{VN})$, giving near-uniform distribution even with a small number of physical nodes.

### Replication

Each key is replicated to $R$ nodes — the primary (determined by consistent hashing) and the next $R-1$ nodes clockwise on the ring. This provides fault tolerance: the data survives up to $R-1$ simultaneous node failures.

Write consistency is controlled by the **write quorum** $W$ — the number of replicas that must acknowledge a write before it's considered successful. Read consistency is controlled by the **read quorum** $R_q$. The system provides strong consistency when:

```math
W + R_q > R
```

This ensures that any read quorum overlaps with any write quorum, guaranteeing that at least one node in the read set has the latest value. Common configurations:

| Configuration | $W$ | $R_q$ | Guarantee |
|--------------|-----|-------|-----------|
| Strong consistency | $\lceil R/2 \rceil + 1$ | $\lceil R/2 \rceil + 1$ | Linearizable reads and writes |
| Read-optimized | $R$ | $1$ | Fast reads, slower writes |
| Write-optimized | $1$ | $R$ | Fast writes, slower reads |
| Eventual consistency | $1$ | $1$ | Fastest, but stale reads possible |

### Linearizable Reads

**Linearizability** is the strongest consistency guarantee: every operation appears to take effect at a single point in time between its invocation and response, and all operations are ordered consistently with real time. For a key-value store, this means a read always returns the value of the most recent completed write.

Achieving linearizable reads in a Raft-based system requires care. A naive approach (read from the leader) can return stale data if the leader has been partitioned and a new leader has been elected. Two correct approaches:

1. **Read through Raft log**: Treat the read as a log entry, commit it through Raft, then apply it. This is correct but slow — every read requires a round of replication.

2. **ReadIndex**: The leader confirms it's still the leader by sending a heartbeat to a majority, then serves the read from its state machine at the committed index. This avoids log replication for reads:

```math
\text{ReadIndex}: \text{confirm leadership} \to \text{wait for} \; \text{commitIndex} \geq \text{readIndex} \to \text{serve from state machine}
```

```mermaid
flowchart TD
    Client["Client Request"]
    Router["Request Router"]
    Hash["Consistent Hash Ring"]
    Primary["Primary Node"]
    R1["Replica 1"]
    R2["Replica 2"]
    Raft["Raft Consensus"]
    SM["State Machine (KV Store)"]

    Client -->|"PUT key=val"| Router
    Router -->|"hash(key)"| Hash
    Hash -->|"Route to primary"| Primary
    Primary -->|"Replicate via Raft"| Raft

    subgraph Raft Cluster
        Raft --> R1
        Raft --> R2
    end

    Raft -->|"Committed"| SM
    SM -->|"ACK"| Client

    Client -->|"GET key"| Router
    Router -->|"hash(key)"| Hash
    Hash -->|"Route to primary"| Primary
    Primary -->|"ReadIndex check"| Raft
    Raft -->|"Leadership confirmed"| SM
    SM -->|"Return value"| Client

    style Raft fill:#e74c3c,color:#fff
    style Hash fill:#3498db,color:#fff
    style SM fill:#2ecc71,color:#fff
```

### Raft Leader Election Sequence

```mermaid
sequenceDiagram
    participant N1 as Node 1 (Follower)
    participant N2 as Node 2 (Follower)
    participant N3 as Node 3 (Follower)

    Note over N1,N3: Term 1: No leader (all followers)
    Note over N1: Election timeout expires first
    N1->>N1: Become Candidate (term 2)
    N1->>N2: RequestVote(term=2, lastLogIndex=5)
    N1->>N3: RequestVote(term=2, lastLogIndex=5)
    N2->>N1: VoteGranted(term=2)
    N3->>N1: VoteGranted(term=2)
    Note over N1: Received majority (3/3) → Leader
    N1->>N2: AppendEntries(heartbeat, term=2)
    N1->>N3: AppendEntries(heartbeat, term=2)

    Note over N1,N3: Term 2: Node 1 is leader
    N1->>N1: Receive client write
    N1->>N2: AppendEntries(entry, term=2)
    N1->>N3: AppendEntries(entry, term=2)
    N2->>N1: ACK(matchIndex=6)
    N3->>N1: ACK(matchIndex=6)
    Note over N1: Entry committed (majority replicated)
```

### Consistent Hashing Ring

```mermaid
gantt
    title Hash Ring Key Distribution (3 nodes, 4 virtual nodes each)
    dateFormat X
    axisFormat %s

    section Node A
        vnode A-0 (keys 0-20)     :0, 20
        vnode A-1 (keys 85-100)   :85, 100
        vnode A-2 (keys 45-55)    :45, 55
        vnode A-3 (keys 120-135)  :120, 135

    section Node B
        vnode B-0 (keys 20-35)    :20, 35
        vnode B-1 (keys 55-70)    :55, 70
        vnode B-2 (keys 100-120)  :100, 120
        vnode B-3 (keys 150-170)  :150, 170

    section Node C
        vnode C-0 (keys 35-45)    :35, 45
        vnode C-1 (keys 70-85)    :70, 85
        vnode C-2 (keys 135-150)  :135, 150
        vnode C-3 (keys 170-180)  :170, 180
```

### Tradeoffs and Alternatives

| Aspect | This Implementation | Alternative | Tradeoff |
|--------|-------------------|-------------|----------|
| **Consensus** | Raft | Multi-Paxos, EPaxos, Viewstamped Replication | Raft is understandable and widely adopted; Multi-Paxos is more flexible but harder to implement correctly; EPaxos eliminates the leader bottleneck but is significantly more complex |
| **Partitioning** | Consistent hashing with virtual nodes | Range partitioning (Bigtable), hash partitioning (Cassandra) | Consistent hashing minimizes data movement on rebalance; range partitioning enables efficient range scans; hash partitioning is simpler but reshuffles on cluster changes |
| **Consistency** | Linearizable via ReadIndex | Eventual consistency, causal consistency | Linearizability is the strongest guarantee but adds latency (heartbeat round-trip); eventual consistency is faster but allows stale reads; causal consistency is a middle ground |
| **Replication** | Raft-based synchronous replication | Chain replication, primary-backup | Raft provides consensus + replication in one protocol; chain replication has higher throughput for reads; primary-backup is simpler but doesn't handle split-brain |
| **Storage engine** | In-memory hash map | LSM tree (RocksDB), B-tree | In-memory is fast and simple; LSM trees handle datasets larger than RAM with good write throughput; B-trees provide better read performance for point lookups |

### Key References

- Ongaro & Ousterhout, "In Search of an Understandable Consensus Algorithm" (2014) — [USENIX ATC](https://raft.github.io/raft.pdf)
- Karger et al., "Consistent Hashing and Random Trees" (1997) — [ACM STOC](https://doi.org/10.1145/258533.258660)
- DeCandia et al., "Dynamo: Amazon's Highly Available Key-Value Store" (2007) — [ACM SOSP](https://doi.org/10.1145/1294261.1294281)
- Herlihy & Wing, "Linearizability: A Correctness Condition for Concurrent Objects" (1990) — [ACM TOPLAS](https://doi.org/10.1145/78969.78972)
- Lamport, "The Part-Time Parliament" (1998) — [ACM TOCS](https://doi.org/10.1145/279227.279229)

## Real-World Applications

Distributed key-value stores are the backbone of modern cloud infrastructure. They provide the fast, reliable data access layer that powers everything from user sessions to service discovery to configuration management. Understanding how they work — especially consensus and consistency — is essential for anyone building or operating distributed systems.

| Industry | Use Case | Impact |
|----------|----------|--------|
| **Cloud infrastructure** | Service discovery and configuration (etcd in Kubernetes, Consul) storing cluster state that must be consistent across all nodes | Enables reliable container orchestration for millions of production clusters; a single inconsistency can cause cascading failures |
| **Session stores** | Distributed session storage (Redis Cluster, Memcached) for web applications serving millions of concurrent users | Provides sub-millisecond session lookups with automatic failover, keeping users logged in even when backend servers restart |
| **Configuration management** | Centralized configuration stores (ZooKeeper, etcd) that distribute settings to thousands of service instances with strong consistency | Ensures all instances see the same configuration simultaneously, preventing split-brain behavior during rolling deployments |
| **Caching** | Distributed caches (Redis, Memcached) that reduce database load by serving frequently accessed data from memory | Reduces database query volume by 80-95%, cutting infrastructure costs and improving response times from 50ms to under 1ms |
| **Microservices** | Feature flags, rate limiting, and distributed locks implemented on top of consistent key-value stores | Enables safe feature rollouts, prevents API abuse, and coordinates access to shared resources across hundreds of microservices |

## Project Structure

```
distributed-kv-store/
├── src/
│   ├── __init__.py
│   ├── raft/
│   │   ├── __init__.py
│   │   ├── node.py                # Raft node with leader election and log replication
│   │   ├── log.py                 # Replicated log with commit tracking
│   │   ├── rpc.py                 # RequestVote and AppendEntries RPC definitions
│   │   └── state.py               # Raft state (follower, candidate, leader) and transitions
│   ├── hashing/
│   │   ├── __init__.py
│   │   ├── consistent_hash.py     # Consistent hash ring with virtual nodes
│   │   ├── partition.py           # Key-to-node mapping and rebalancing
│   │   └── ring_visualizer.py     # Hash ring visualization for debugging
│   ├── storage/
│   │   ├── __init__.py
│   │   ├── kv_store.py            # In-memory key-value store (state machine)
│   │   ├── snapshot.py            # State machine snapshots for log compaction
│   │   └── wal.py                 # Write-ahead log for crash recovery
│   └── replication/
│       ├── __init__.py
│       ├── replicator.py          # Multi-replica write propagation with quorum
│       ├── consistency.py         # Consistency level enforcement (strong, eventual, quorum)
│       └── linearizable.py        # Linearizable read implementation (ReadIndex protocol)
├── requirements.txt
├── .gitignore
└── README.md
```

## Quick Start

```bash
pip install -r requirements.txt

# Start a 3-node Raft cluster and observe leader election
python -m src.raft.node --cluster-size 3 --verbose

# Put and get keys with linearizable consistency
python -m src.storage.kv_store --nodes 3 --consistency strong --operations 100

# Visualize the consistent hash ring with virtual nodes
python -m src.hashing.consistent_hash --nodes 5 --vnodes 150 --keys 10000

# Simulate a node failure and observe Raft recovery
python -m src.raft.node --cluster-size 5 --kill-node 2 --after 10

# Run replication with quorum writes and reads
python -m src.replication.replicator --replicas 3 --write-quorum 2 --read-quorum 2 --operations 1000
```

## Implementation Details

### What makes this non-trivial

- **Raft leader election with split vote handling**: The implementation uses randomized election timeouts (150-300ms simulated) to prevent split votes. When a split vote occurs (no candidate gets a majority), all candidates time out and start a new election with fresh random timeouts. The implementation correctly handles the case where a candidate receives a vote response for a stale term.
- **Log replication with consistency checks**: Each `AppendEntries` RPC includes the previous log entry's index and term. The follower rejects the RPC if its log doesn't match at that position, causing the leader to decrement `nextIndex` and retry. This backtracking mechanism ensures logs converge even after leader changes, and the implementation optimizes it with a conflict term hint to skip entire terms at once.
- **Consistent hashing with minimal disruption**: When a node joins or leaves, only the keys in the affected range of the hash ring are moved. The implementation computes the exact set of keys that need to migrate and simulates the transfer, tracking the number of keys moved vs. total keys to verify that disruption is $O(K/N)$.
- **Linearizable reads via ReadIndex**: The implementation confirms leadership by sending a heartbeat round before serving reads. It tracks the commit index at the time of the read request and waits for the state machine to apply all entries up to that index before returning the result. This ensures the read reflects all committed writes, even those from a previous leader.
- **Quorum intersection for consistency**: The replication layer enforces the $W + R_q > R$ invariant. When a client specifies a consistency level, the system computes the required quorum sizes and waits for the appropriate number of acknowledgments. The implementation detects and reports when the requested consistency level is impossible given the current number of live replicas.
