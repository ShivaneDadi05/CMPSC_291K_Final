"""
Agent moves. Each move is a rewrite that provably preserves the circuit.

LowertoAnd, ShareControls, Slide, KickBack

Interface: sites(dag) lists node ids where the move is legal now (this is the
action mask); apply(dag, site) returns a new DAG and never edits its argument.
Moves do not run cleanup passes; the environment does that after each step.
Site ids are valid only for the DAG they were computed on.
"""

from __future__ import annotations

from dataclasses import replace

from . import slide_table
from .circuits import M as _M, P as _P, X as _X, INIT as _INIT, adder_gates, ctrl_adder_mid, gradient_prep
from .commute import touch, value_preserved, walk_z
from .dag import CircuitDAG, Node


class Move:
    name = "move"

    def sites(self, dag: CircuitDAG) -> list[int]:
        return [nid for nid in dag.nodes if self.legal(dag, nid)]

    def legal(self, dag: CircuitDAG, nid: int) -> bool:
        raise NotImplementedError

    def apply(self, dag: CircuitDAG, nid: int) -> CircuitDAG:
        if not self.legal(dag, nid):
            raise ValueError(f"{self.name}: not a legal site: {nid}")
        new = dag.copy()
        self._edit(new, nid)
        return new

    def _edit(self, dag: CircuitDAG, nid: int) -> None:
        raise NotImplementedError


class LowerToAnd(Move):
    """A Toffoli whose target is known to be |0> becomes a temporary AND
    (4 T instead of 7; Gidney 2018, building on Jones 2013).

    Legal when the node is an unconditioned doubly controlled X, not already
    an AND, and walking its target wire backwards passes only gates that are
    Z-type on that wire before reaching the wire's INIT. Z-type gates (controls,
    phases) leave |0> unchanged, so the target is still exactly |0>.
    The edit only sets the flag; the gates on the graph are unchanged."""
    name = "lower_to_and"

    def legal(self, dag: CircuitDAG, nid: int) -> bool:
        node = dag.nodes[nid]
        if node.kind != "X" or len(node.controls) != 2 or node.is_and or node.cond is not None:
            return False
        _, blocker = walk_z(dag, nid, node.target, forward=False)
        return blocker is not None and dag.nodes[blocker].kind == "INIT"

    def _edit(self, dag: CircuitDAG, nid: int) -> None:
        dag.replace(nid, replace(dag.nodes[nid], is_and=True))


class Slide(Move):
    """Slide a measurement back past the gate just before it on its wire.

    One move covers three constructions from the literature:
      - first slide of an inserted M_X past the uncompute Toffoli:
        measurement-based uncomputation (Gidney 2018; Jones 2013),
      - further slides of an M_X: measuring an ancilla early,
      - slides of an output qubit's final M_Z: measuring a control early
        (semiclassical QFT, Griffiths and Niu 1996; iterative phase estimation).
    The site is the measurement node. See slide_table.py for the rules."""
    name = "slide"

    def _rule(self, dag: CircuitDAG, nid: int):
        node = dag.nodes[nid]
        if node.kind != "M":
            return None
        if "gradient" in dag.meta and node.target in dag.meta["gradient"][1]:
            return None        # the register's end: sliding it back would consume |Phi_b>
        prev = node.prev[node.target]
        if prev is None:
            return None
        r = slide_table.slide(dag.nodes[prev], node.target, node.basis, nid)
        return None if r.action == "blocked" else (prev, r)

    def legal(self, dag: CircuitDAG, nid: int) -> bool:
        return self._rule(dag, nid) is not None

    def _edit(self, dag: CircuitDAG, nid: int) -> None:
        prev, r = self._rule(dag, nid)
        if r.action == "delete":
            dag.remove(prev)
        elif r.action == "relabel":
            dag.remove(prev)
            dag.replace(nid, replace(dag.nodes[nid], basis=r.basis))
        else:                                  # "replace": the new gate keeps G's place
            dag.replace(prev, r.gate)          # on its other wires; t is dropped


class ShareControls(Move):
    """Toffolis with the same controls {x, y} share one AND into an ancilla t.

    A Toffoli is *free* if it does not compute or uncompute an ancilla: its
    target is an input wire, or it is neither the first nor the last gate on
    its target wire. Two cases, both at a site u:

      pair:   u and the next Toffoli v on {x, y} are both free. They become
              Toffoli x,y -> fresh t; CNOT t -> a; ...; CNOT t -> b;
              Toffoli x,y -> t; clean release of t.
      extend: u is the uncompute of an ancilla t whose compute is a Toffoli
              on {x, y}, and the next Toffoli v on {x, y} is free. v becomes
              CNOT t -> b and the uncompute moves to just after it.

    In both cases x and y must keep their values from u to v. Each application
    removes at least one free Toffoli and no move creates one, so episodes
    terminate. Standard identity (ancilla form of multiply-controlled gates,
    Barenco et al. 1995). Uphill on its own: the saving comes from Lower to AND
    and Slide afterwards. The new compute is a plain Toffoli; lowering it is a
    separate move."""
    name = "share_controls"

    @staticmethod
    def _is_toffoli(n: Node) -> bool:
        return n.kind == "X" and len(n.controls) == 2 and n.cond is None

    def _free(self, dag: CircuitDAG, nid: int) -> bool:
        node = dag.nodes[nid]
        t = node.target
        if t in dag.inputs:
            return True
        chain = [n for n in dag.wire_nodes(t) if dag.nodes[n].kind not in ("INIT", "RELEASE", "M")]
        return nid not in (chain[0], chain[-1])

    def _share_register(self, dag: CircuitDAG, u: int) -> bool:
        """u is the last gate on an ancilla whose first gate is a Toffoli on
        the same controls: t holds x AND y between them."""
        node = dag.nodes[u]
        t = node.target
        if t in dag.inputs:
            return False
        chain = [n for n in dag.wire_nodes(t) if dag.nodes[n].kind not in ("INIT", "RELEASE", "M")]
        first = dag.nodes[chain[0]]
        return (len(chain) >= 2 and chain[-1] == u and chain[0] != u
                and self._is_toffoli(first) and set(first.controls) == set(node.controls)
                and value_preserved(dag, chain[0], u, node.controls[0])
                and value_preserved(dag, chain[0], u, node.controls[1]))

    def _partner(self, dag: CircuitDAG, u: int) -> int | None:
        g = dag.nodes[u]
        x, y = g.controls
        for nid in dag.walk(u, x):
            h = dag.nodes[nid]
            if (self._is_toffoli(h) and set(h.controls) == {x, y} and h.target != g.target
                    and self._free(dag, nid) and value_preserved(dag, u, nid, y)):
                return nid
            if touch(h, x) != "Z":
                return None
        return None

    def _mode(self, dag: CircuitDAG, u: int):
        g = dag.nodes[u]
        if not self._is_toffoli(g):
            return None
        if self._free(dag, u):
            v = self._partner(dag, u)
            return ("pair", v) if v is not None else None
        if self._share_register(dag, u):
            v = self._partner(dag, u)
            return ("extend", v) if v is not None else None
        return None

    def legal(self, dag: CircuitDAG, nid: int) -> bool:
        return self._mode(dag, nid) is not None

    def _edit(self, dag: CircuitDAG, u: int) -> None:
        mode, v = self._mode(dag, u)
        x, y = dag.nodes[u].controls
        b = dag.nodes[v].target
        if mode == "pair":
            a = dag.nodes[u].target
            t = dag.new_wire()
            init = dag.insert(Node(kind="INIT", target=t), after={t: None})
            up = dag.nodes[u].prev
            comp = dag.insert(Node(kind="X", target=t, controls=(x, y)),
                              after={x: up[x], y: up[y], t: init})
            prev_a = dag.nodes[u].prev[a]
            dag.remove(u)
            last_t = dag.insert(Node(kind="X", target=a, controls=(t,)), after={a: prev_a, t: comp})
            end_t = None
        else:                                  # extend an existing register t
            t = dag.nodes[u].target
            last_t = dag.nodes[u].prev[t]
            end_t = dag.nodes[u].next[t]       # its RELEASE or M, kept in place after the move
            dag.remove(u)
        vp = dict(dag.nodes[v].prev)
        dag.remove(v)
        cn_b = dag.insert(Node(kind="X", target=b, controls=(t,)), after={b: vp[b], t: last_t})
        unc = dag.insert(Node(kind="X", target=t, controls=(x, y)),
                         after={x: vp[x], y: vp[y], t: cn_b})
        if end_t is None:
            dag.insert(Node(kind="RELEASE", target=t, clean=True), after={t: unc})


class KickBack(Move):
    """Replace a run of controlled rotations onto one qubit by an addition
    into a phase-gradient register (Nam, Su, Maslov 2020; Gidney 2018 adder).

    A run on wire q is a maximal sequence of consecutive gates on q's wire
    (nothing else in between) that are unconditioned P(num, k) with target q
    and one control x_l. Together they apply exp(2 pi i q Y / 2^b) with
    Y = sum_l c_l x_l and c_l = num_l 2^(b-1-k_l). The edit, in place:
      y_l = AND(q, x_l)              fresh ancillas
      g[window] += sum |c_l| y_l      Gidney adder (X on the window before and
                                      after if the signs are negative: subtract)
      M_X y_l, CZ(q, x_l) if 1        measurement uncompute
    The register |Phi_b> is created by the first kick back (prep at the start
    of its wires, M_Z at the end; it stays a product state, so measuring it
    at the end is exact) and reused afterwards. b is fixed for the circuit:
    1 + the largest k of any phase gate when the register is created.

    Preconditions: every |c_l| is an integer power of two, the exponents are
    distinct and contiguous (low..hi) with hi >= b-2, partners distinct, all
    signs equal. The QFT satisfies them for b = n. Legal only if the edited
    DAG is acyclic. The site is the first rotation of the run."""
    name = "kick_back"

    def __init__(self, adder: str = "fast"):
        """adder: how the addition is done. Same phase, different trade, for a
        run of m rotations:
          fast  8m T,      2m ancillas  (AND each addend bit, then Gidney adder)
          mid   8m + 4 T,  m ancillas   (controlled Gidney adder: carries from
                                         the partner wires, sum bits written
                                         by Toffolis from q)
        mid writes to the partner wires inside the block and restores them.
        A third variant on a Cuccaro adder (12m + 4 T, 1 ancilla) was tried
        and never won under the FLASQ cost model; see circuits.ctrl_adder_lean."""
        assert adder in ("fast", "mid")
        self.adder = adder
        self.name = "kick_back" if adder == "fast" else f"kick_back_{adder}"

    @staticmethod
    def _rot(n: Node, q: int) -> bool:
        return n.kind == "P" and n.target == q and len(n.controls) == 1 and n.cond is None

    @staticmethod
    def _b(dag: CircuitDAG) -> int:
        if "gradient" in dag.meta:
            return dag.meta["gradient"][0]
        return 1 + max(n.k for n in dag.nodes.values() if n.kind == "P")

    def _run(self, dag: CircuitDAG, nid: int):
        node = dag.nodes[nid]
        q = node.target
        if not self._rot(node, q):
            return None
        prev = node.prev[q]
        if prev is not None and self._rot(dag.nodes[prev], q):
            return None                          # not the first of its run
        run = [nid]
        for m in dag.walk(nid, q):
            if not self._rot(dag.nodes[m], q):
                break
            run.append(m)
        b = self._b(dag)
        terms = []                               # (exponent, sign, member, partner)
        for m in run:
            g = dag.nodes[m]
            if g.k > b - 1 or g.num == 0:
                return None
            mag = abs(g.num) * 2 ** (b - 1 - g.k)
            if mag & (mag - 1):
                return None                      # not a power of two
            terms.append((mag.bit_length() - 1, 1 if g.num > 0 else -1, m, g.controls[0]))
        exps = sorted(t[0] for t in terms)
        if (len(set(exps)) != len(exps) or exps != list(range(exps[0], exps[-1] + 1))
                or exps[-1] < b - 2 or len({t[1] for t in terms}) != 1
                or len({t[3] for t in terms}) != len(terms)):
            return None
        return q, b, terms

    def _build(self, dag: CircuitDAG, nid: int):
        """The edited copy, or None if the run is not eligible or the edit
        would create a cycle."""
        r = self._run(dag, nid)
        if r is None:
            return None
        q, b, terms = r
        new = dag.copy()
        if "gradient" not in new.meta:
            reg = [new.new_wire() for _ in range(b)]
            new.splice(gradient_prep(reg), {w: None for w in reg})
            for w in reg:
                new.insert(Node(kind="M", target=w, basis="Z"), after={w: new.tail[w]})
            new.meta["gradient"] = (b, tuple(reg))
        reg = list(new.meta["gradient"][1])
        terms.sort()                             # by exponent
        low, hi = terms[0][0], terms[-1][0]
        window = reg[low:]
        mw = len(window)
        # frontier on data wires: just before each member, then remove members
        # the run is consecutive on q: its frontier there is the head's prev
        frontier = {q: new.nodes[nid].prev[q]}
        for _, _, m, x in terms:
            frontier[x] = new.nodes[m].prev[x]
        # register frontier. Earlier additions are whole blocks (meta "blocks"):
        # a block is "before" if any of its nodes is an ancestor of the new
        # block's inputs, and the new block goes after all of every before
        # block. Placing per qubit instead can interleave two additions
        # mid-carry, which is wrong even when the DAG stays acyclic.
        anc = new.ancestors(frontier.values())
        before = set()
        for blk in new.meta.get("blocks", ()):
            if any(n in anc for n in blk):
                before |= blk
        for w in window:
            chain = new.wire_nodes(w)
            pos = chain[2]                       # INIT, H, P: end of prep
            for n in chain:
                if n in before:
                    pos = n
            frontier[w] = pos
        for _, _, m, _ in terms:
            new.remove(m)
        neg = terms[0][1] < 0
        flip = [_X(w) for w in window] if neg else []
        xs = [None] * mw                          # addend wire per window position
        for e, _, _, x in terms:
            xs[e - low] = x
        if self.adder == "fast":                 # AND each addend bit, plain Gidney adder
            ys = [new.new_wire() for _ in terms]
            cs = [None] + [new.new_wire() for _ in range(mw - 1)]
            a = [None] * mw
            for (e, _, _, _), y in zip(terms, ys):
                a[e - low] = y
            gates = []
            for (_, _, _, x), y in zip(terms, ys):
                gates += [_INIT(y), _X(y, q, x, is_and=True)]
            gates += flip
            body = adder_gates(a, window, cs, gidney=True)
            fresh = ys + cs[1:]
        else:                                    # "mid": controlled Gidney adder on the data wires
            cs = [None] + [new.new_wire() for _ in range(mw - 1)]
            gates = list(flip)
            body = ctrl_adder_mid(q, xs, window, cs)
            fresh = cs[1:]
        for w in fresh:
            frontier[w] = None
        off = len(gates)                         # body conds index the body: shift them
        gates += [dict(g, cond=g["cond"] + off) if g.get("cond") is not None else g for g in body]
        gates += flip
        if self.adder == "fast":
            for (_, _, _, x), y in zip(terms, ys):
                k = len(gates)
                gates += [_M(y, "X"), _P(x, 1, 0, q, cond=k)]
        ids = new.splice(gates, frontier)
        blk = frozenset(i for i in ids if set(new.nodes[i].wires) & set(reg))
        new.meta["blocks"] = new.meta.get("blocks", ()) + (blk,)
        try:
            new.topological_order()
        except ValueError:
            return None
        return new

    def legal(self, dag: CircuitDAG, nid: int) -> bool:
        return self._build(dag, nid) is not None

    def apply(self, dag: CircuitDAG, nid: int) -> CircuitDAG:
        new = self._build(dag, nid)
        if new is None:
            raise ValueError(f"{self.name}: not a legal site: {nid}")
        return new


MOVES: list[Move] = [LowerToAnd(), Slide(), ShareControls(),
                     KickBack("fast"), KickBack("mid")]
