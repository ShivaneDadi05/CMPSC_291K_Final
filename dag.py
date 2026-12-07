"""
state represantation of the circuit as a DAG. everything is kind of built off this

Every gate is a Node. A node points to the previous and next node on each
wire it touches. Every wire is one straight chain: wires are never reused,
so an ancilla allocation gets a fresh wire id. Moves are built only from
remove / insert / replace / copy, and validate() checks the invariants.

Effectively the dag is a set of linked lists with shared nodes

Main reference for the dag: https://arxiv.org/html/2204.09033v2#S2
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field, replace as _replace
from dataclasses import dataclass, field

"""
The kinds of nodes in the DAG. 
X is just the X gate. k = 0: X, k = 1: CNOT, k = 2: Toffoli.
P is a phase gate. k = 0: Z, k = 1: S, k = 2: T.
H is a Hadamard gate. 
INIT is a gate that initializes a wire to |0>. 
M is a measurement gate. 
RELEASE is a gate that releases a wire to |1>.
"""

KINDS = ("X", "P", "H", "INIT", "M", "RELEASE")



# ---------- classical conditions ----------
# A condition says when a gate is applied, as a parity of ANDs of measurement
# outcomes: apply iff XOR over terms of (AND of the outcomes in the term) = 1.
# Stored as a sorted tuple of sorted tuples of measurement node ids.
#   None            always applied (unconditioned)
#   ((5,),)         if m5 = 1
#   ((5, 9),)       if m5 = 1 and m9 = 1          (what a slide produces)
#   ((5,), (9,))    if m5 != m9                   (what a merge produces)
#   ()              never applied: delete the gate

def cond_normalize(terms) -> tuple | None:
    acc: set = set()
    for term in terms:
        acc ^= {tuple(sorted(set(term)))}        # equal terms cancel (XOR)
    if acc == {()}:
        return None
    return tuple(sorted(acc))


def _terms(cond) -> tuple:
    return ((),) if cond is None else cond


def cond_and(cond, m: int) -> tuple | None:
    """Condition for 'cond holds and measurement m gave 1'."""
    return cond_normalize([(*term, m) for term in _terms(cond)])


def cond_xor(a, b) -> tuple | None:
    """Condition of two identical self-inverse gates merged into one."""
    return cond_normalize([*_terms(a), *_terms(b)])


def cond_measurements(cond) -> set[int]:
    return set() if cond is None else {m for term in cond for m in term}


def cond_eval(cond, outcome: dict[int, int]) -> bool:
    if cond is None:
        return True
    return sum(all(outcome[m] for m in term) for term in cond) % 2 == 1


@dataclass
class Node:
    kind: str                         # one of KINDS
    target: int                       # wire id
    controls: tuple[int, ...] = ()    # wire ids
    k: int = 0                        # phase gate: diag(1, exp(i*pi*num/2**k))
    num: int = 1                      # T = (num=1,k=2), T^dag = (num=-1,k=2), S = (1,1), Z = (1,0)
    basis: str = ""                   # "X" or "Z" on M nodes
    is_and: bool = False              # doubly controlled X onto a known |0> target
    cond: tuple | None = None         # see 'classical conditions' above; None = always
    clean: bool = False               # on RELEASE: wire returns to |0>
    prev: dict[int, int | None] = field(default_factory=dict)
    next: dict[int, int | None] = field(default_factory=dict)

    @property
    def wires(self) -> tuple[int, ...]:
        return (*self.controls, self.target)

    def role(self, wire: int) -> str:
        """'control' or 'target' on the given wire."""
        if wire == self.target:
            return "target"
        if wire in self.controls:
            return "control"
        raise ValueError(f"node does not touch wire {wire}")

    def spec(self) -> dict:
        """The gate without its links: what to_gates() returns."""
        return dict(kind=self.kind, target=self.target, controls=self.controls,
                    k=self.k, num=self.num, basis=self.basis, is_and=self.is_and,
                    cond=self.cond, clean=self.clean)


class CircuitDAG:
    def __init__(self) -> None:
        self.nodes: dict[int, Node] = {}
        self.head: dict[int, int | None] = {}   # first node on each wire
        self.tail: dict[int, int | None] = {}   # last node on each wire
        self.inputs: list[int] = []             # data wires present at the start
        self._next_id = 0
        self._next_wire = 0
        self.meta: dict = {}                    # e.g. meta["gradient"] = (b, wires LSB first)

    # ---------- construction ----------

    def new_wire(self, is_input: bool = False) -> int:
        w = self._next_wire
        self._next_wire += 1
        self.head[w] = self.tail[w] = None
        if is_input:
            self.inputs.append(w)
        return w

    def append(self, node: Node) -> int:
        """Add a node at the end of every wire it touches."""
        return self.insert(node, after={w: self.tail[w] for w in node.wires})

    @classmethod
    def from_gates(cls, gates: list[dict], n_inputs: int) -> "CircuitDAG":
        """Build from a gate list. Wires 0..n_inputs-1 are inputs; any other
        wire id appearing in an INIT is created on the fly."""
        dag = cls()
        for _ in range(n_inputs):
            dag.new_wire(is_input=True)
        id_map: dict[int, int] = {}   # gate index -> node id, for cond fields
        for i, g in enumerate(gates):
            g = dict(g)
            if g["kind"] == "INIT":
                while dag._next_wire <= g["target"]:
                    dag.new_wire()
            c = g.get("cond")
            if c is not None:                     # an index, or a list of lists of indices
                terms = [[c]] if isinstance(c, int) else c
                g["cond"] = cond_normalize([[id_map[i] for i in term] for term in terms])
            id_map[i] = dag.append(Node(**g))
        return dag

    # ---------- the four primitive edits ----------

    def insert(self, node: Node, after: dict[int, int | None]) -> int:
        """Insert node so that on each wire w it comes right after after[w]
        (None means at the start of the wire). Returns the new node id."""
        assert set(after) == set(node.wires), "need a position on every wire"
        nid = self._next_id
        self._next_id += 1
        node.prev, node.next = {}, {}
        for w, p in after.items():
            n = self.head[w] if p is None else self.nodes[p].next[w]
            node.prev[w], node.next[w] = p, n
            if p is None:
                self.head[w] = nid
            else:
                self.nodes[p].next[w] = nid
            if n is None:
                self.tail[w] = nid
            else:
                self.nodes[n].prev[w] = nid
        self.nodes[nid] = node
        return nid

    def remove(self, nid: int) -> None:
        """Splice a node out of every wire it touches."""
        node = self.nodes.pop(nid)
        for w in node.wires:
            p, n = node.prev[w], node.next[w]
            if p is None:
                self.head[w] = n
            else:
                self.nodes[p].next[w] = n
            if n is None:
                self.tail[w] = p
            else:
                self.nodes[n].prev[w] = p

    def replace(self, nid: int, new: Node) -> int:
        """Replace a node in place. If the new node touches the same wires it
        keeps the same id; otherwise it is reinserted and gets a new id."""
        old = self.nodes[nid]
        if set(new.wires) == set(old.wires):
            new.prev, new.next = dict(old.prev), dict(old.next)
            self.nodes[nid] = new
            return nid
        anchor = {w: old.prev[w] for w in old.wires}
        self.remove(nid)
        missing = set(new.wires) - set(anchor)
        assert not missing, f"new node touches wires {missing} the old one did not"
        return self.insert(new, after={w: anchor[w] for w in new.wires})

    def splice(self, gates: list[dict], frontier: dict[int, int | None]) -> list[int]:
        """Insert a gate list as one block. frontier[w] is the node the block
        starts after on wire w (None: start of the wire, e.g. a fresh ancilla).
        Each gate goes right after the previous block gate on each of its
        wires. cond fields may refer to earlier gates of the list by index
        (an int, or a list of lists of ints), as in from_gates."""
        fr = dict(frontier)
        ids: list[int] = []
        for g in gates:
            g = dict(g)
            c = g.get("cond")
            if c is not None:
                terms = [[c]] if isinstance(c, int) else c
                g["cond"] = cond_normalize([[ids[i] for i in term] for term in terms])
            node = Node(**g)
            nid = self.insert(node, after={w: fr[w] for w in node.wires})
            for w in node.wires:
                fr[w] = nid
            ids.append(nid)
        return ids

    def ancestors(self, nids) -> set[int]:
        """All nodes with a path (wire or classical edge) into any of nids,
        including nids themselves."""
        seen, stack = set(), [n for n in nids if n is not None]
        while stack:
            n = stack.pop()
            if n in seen:
                continue
            seen.add(n)
            node = self.nodes[n]
            stack.extend(p for p in node.prev.values() if p is not None)
            stack.extend(cond_measurements(node.cond))
        return seen

    def copy(self) -> "CircuitDAG":
        """Independent copy that keeps every node id. Node fields are immutable
        (ints, strings, tuples), so only the link dicts need fresh copies;
        this is much faster than copy.deepcopy."""
        new = CircuitDAG.__new__(CircuitDAG)
        new.nodes = {nid: _replace(n, prev=dict(n.prev), next=dict(n.next))
                     for nid, n in self.nodes.items()}
        new.head = dict(self.head)
        new.tail = dict(self.tail)
        new.inputs = list(self.inputs)
        new._next_id = self._next_id
        new._next_wire = self._next_wire
        new.meta = dict(self.meta)              # values are immutable tuples
        return new

    # ---------- walking ----------

    def walk(self, nid: int, wire: int, forward: bool = True):
        """Yield node ids along a wire, starting after nid (exclusive)."""
        cur = self.nodes[nid].next[wire] if forward else self.nodes[nid].prev[wire]
        while cur is not None:
            yield cur
            cur = self.nodes[cur].next[wire] if forward else self.nodes[cur].prev[wire]

    def wire_nodes(self, wire: int) -> list[int]:
        out, cur = [], self.head[wire]
        while cur is not None:
            out.append(cur)
            cur = self.nodes[cur].next[wire]
        return out

    # ---------- ordering ----------

    def topological_order(self) -> list[int]:
        """Kahn's algorithm over wire edges plus classical edges. Ties are
        broken by node id, so the order is deterministic."""
        indeg = {nid: 0 for nid in self.nodes}
        succ: dict[int, list[int]] = {nid: [] for nid in self.nodes}
        for nid, node in self.nodes.items():
            preds = {p for p in node.prev.values() if p is not None}
            preds |= cond_measurements(node.cond)
            for p in preds:
                succ[p].append(nid)
                indeg[nid] += 1
        ready = sorted(n for n, d in indeg.items() if d == 0)
        queue, order = deque(ready), []
        while queue:
            n = queue.popleft()
            order.append(n)
            for s in sorted(succ[n]):
                indeg[s] -= 1
                if indeg[s] == 0:
                    queue.append(s)
        if len(order) != len(self.nodes):
            raise ValueError("cycle in DAG")
        return order

    def to_gates(self) -> list[dict]:
        """Gate list in a topological order. cond fields are rewritten to
        indices into this list."""
        order = self.topological_order()
        pos = {nid: i for i, nid in enumerate(order)}
        gates = []
        for nid in order:
            g = self.nodes[nid].spec()
            if g["cond"] is not None:
                g["cond"] = tuple(tuple(pos[m] for m in term) for term in g["cond"])
            gates.append(g)
        return gates

    # ---------- invariants ----------

    def validate(self) -> None:
        for nid, node in self.nodes.items():
            assert node.kind in KINDS, f"{nid}: bad kind {node.kind}"
            assert len(set(node.wires)) == len(node.wires), f"{nid}: repeated wire"
            assert set(node.prev) == set(node.wires) == set(node.next), f"{nid}: links"
            for w in node.wires:
                p, n = node.prev[w], node.next[w]
                if p is None:
                    assert self.head[w] == nid, f"{nid}: head of wire {w}"
                else:
                    assert self.nodes[p].next[w] == nid, f"{nid}: prev link on {w}"
                if n is None:
                    assert self.tail[w] == nid, f"{nid}: tail of wire {w}"
                else:
                    assert self.nodes[n].prev[w] == nid, f"{nid}: next link on {w}"
            assert node.cond != (), f"{nid}: never-applied gate should be deleted"
            for m in cond_measurements(node.cond):
                assert m in self.nodes and self.nodes[m].kind == "M", f"{nid}: cond {m} is not an M"
            if node.kind in ("INIT", "M", "RELEASE", "H"):
                assert not node.controls, f"{nid}: {node.kind} cannot have controls"
        for w in self.head:
            chain = self.wire_nodes(w)
            assert len(chain) == len(set(chain)), f"wire {w} loops"
            if chain and w not in self.inputs:
                assert self.nodes[chain[0]].kind == "INIT", f"wire {w} has no INIT"
        self.topological_order()   # raises on a cycle
