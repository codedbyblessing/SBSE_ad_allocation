import ast, copy, random, numpy as np
from sbse_core import decode, assess, exact_optimum

ALLOC_FILE = "allocators.py"
CMP_SWAP = {ast.Lt: ast.LtE, ast.LtE: ast.Lt, ast.Gt: ast.GtE, ast.GtE: ast.Gt,
            ast.Eq: ast.NotEq, ast.NotEq: ast.Eq, ast.In: ast.NotIn, ast.NotIn: ast.In}
BIN_SWAP = {ast.Add: ast.Sub, ast.Sub: ast.Add, ast.Mult: ast.Div, ast.Div: ast.Mult}

def mutation_points(func_name, src):
    """Every (node index, operator) we can mutate inside one function."""
    tree = ast.parse(src)
    fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == func_name)
    pts = []
    for i, node in enumerate(ast.walk(fn)):
        if isinstance(node, ast.Compare) and type(node.ops[0]) in CMP_SWAP:
            pts.append((i, "ROR"))          # relational operator replacement
        elif isinstance(node, ast.BinOp) and type(node.op) in BIN_SWAP:
            pts.append((i, "AOR"))          # arithmetic operator replacement
        elif isinstance(node, ast.Constant) and type(node.value) in (int, float) and not isinstance(node.value, bool):
            pts.append((i, "CRP"))          # constant replacement
        elif isinstance(node, ast.BoolOp):
            pts.append((i, "LCR"))          # and <-> or
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
            pts.append((i, "UOD"))          # drop 'not'
        elif isinstance(node, (ast.Continue, ast.Break)):
            pts.append((i, "SDL"))          # statement deletion
    return pts

def make_mutant(func_name, src, point):
    idx, op = point
    tree = ast.parse(src)
    fn = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == func_name)
    nodes = list(ast.walk(fn))
    node = nodes[idx]
    if op == "ROR":
        node.ops[0] = CMP_SWAP[type(node.ops[0])]()
    elif op == "AOR":
        node.op = BIN_SWAP[type(node.op)]()
    elif op == "CRP":
        node.value = node.value + 1 if node.value == 0 else node.value * (2 if isinstance(node.value, int) else 1.1)
        if isinstance(node.value, float) and float(node.value).is_integer() and isinstance(nodes[idx].value, int):
            node.value = int(node.value)
    elif op == "LCR":
        node.op = ast.Or() if isinstance(node.op, ast.And) else ast.And()
    elif op == "UOD":
        class Drop(ast.NodeTransformer):
            def visit_UnaryOp(self, n):
                return n.operand if n is node else self.generic_visit(n)
        Drop().visit(fn)
    elif op == "SDL":
        class Del(ast.NodeTransformer):
            def generic_visit(self, n):
                return ast.Pass() if n is node else super().generic_visit(n)
        Del().visit(fn)
    ast.fix_missing_locations(tree)
    ns = {}
    exec(compile(tree, f"<mutant {func_name}:{idx}:{op}>", "exec"), ns)
    return ns[func_name]

def kill_matrix(func_name, points, suite_X, criterion="verdict"):
    """killed[m] = True if some scenario in the suite exposes mutant m.

    criterion="verdict": the oracle's failure verdict (which rules broke) changes  -> realistic
    criterion="output":  any number in the oracle report changes                  -> very strong
    """
    import allocators
    from sbse_search import evaluate
    src = open(ALLOC_FILE).read()
    orig = getattr(allocators, func_name)
    scs = [decode(x) for x in suite_X]
    opts = [exact_optimum(sc) for sc in scs]
    def obs(fn, x, sc, opt):
        if criterion == "verdict":
            return evaluate(x, fn, opt)[1]
        r = assess(sc, fn(sc))
        return tuple(round(v, 4) for v in r.values())
    ref = [obs(orig, x, sc, o) for x, sc, o in zip(suite_X, scs, opts)]
    killed = []
    for pt in points:
        try:
            mut = make_mutant(func_name, src, pt)
            k = any(obs(mut, x, sc, o) != r for x, sc, o, r in zip(suite_X, scs, opts, ref))
        except Exception:
            k = True                         # crash = detected
        killed.append(k)
    return np.array(killed)


def suite_from_run(run, k=5):
    """The test suite a run hands to developers: its top-k non-dominated scenarios by severity."""
    from pymoo.util.nds.non_dominated_sorting import NonDominatedSorting
    F = run["F"]
    M = np.c_[-F[:, 0], -F[:, 1], F[:, 2]]
    nd = NonDominatedSorting().do(M, only_non_dominated_front=True)
    order = list(nd[np.argsort(-F[nd, 0])])
    rest = [i for i in np.argsort(-F[:, 0]) if i not in set(order)]
    return run["X"][(order + rest)[:k]]


def mutation_score_for_run(run, k=5, criterion="verdict"):
    from sbse_core import set_event
    from sbse_search import SUBJECTS
    set_event(run["event"])
    fn = SUBJECTS[run["subject"]]
    pts = mutation_points(fn, open(ALLOC_FILE).read())
    killed = kill_matrix(fn, pts, suite_from_run(run, k), criterion)
    return float(killed.mean()), killed
