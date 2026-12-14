from scripts.experiments.math_tutor_opd.arithmetic_check import ArithmeticCheck, decide, value


def test_prefix_bindings_and_numeric_conflict():
    check=ArithmeticCheck("(2+3)*4 =")
    assert check.step('This expression can be written as "A * B", where A = (2 + 3), B = 4.')["status"]=="consistent"
    out=check.step("A = 5 = 6.")
    assert out["status"]=="conflict"
    assert any(v["left"]=="5" and v["right"]=="6" for v in out["checks"])
    assert check.step("Then the answer is 20.")["status"]=="consistent"


def test_unknown_and_partial_claims():
    c=ArithmeticCheck("a story problem")
    assert c.step("Add the two counts.")["status"]=="unknown"
    assert c.step("Weight = 3.14.")["status"]=="unknown"
    assert c.step("X + Y = 3.")["status"]=="unknown"
    assert c.step("Define C = 6.")["status"]=="unknown"
    assert c.step("C / 4 = 3 / 2.")["status"]=="consistent"


def test_math_scope_and_prefix_gate():
    assert value("-3 * (-2) + 1",{})==7
    for text in ("(3", "1 / 0", "Z", "2 ** 128", "4.6", "call()", "5 // 2"):
        assert value(text,{}) is None
    checks=[{"status":"consistent"},{"status":"unknown"},{"status":"conflict"}]
    assert decide(checks,[0,.6,.99],.5)==3
    assert decide(checks,[0,.4,.99],.5)==2


def test_unsupported_step_abstains_on_whole_claim():
    for step in ("2 ^ 3 = 8.", "2 % 3 = 2.", "2 < 3 = 3.", "√4 = 2.", "2:3 = 3."):
        assert ArithmeticCheck("2+2 =").step(step)==dict(status="unknown",checks=[])


def test_routed_reads_only_the_current_prefix():
    from scripts.experiments.math_tutor_opd.check_arithmetic_solution import locate
    prefixes=[]
    def model(q,prefix):
        prefixes.append(prefix.copy())
        return (.9 if len(prefix)==1 else .1),.5
    assert locate("2+2 =",["Explain the work.","The answer is 5."],model,True)["first_error"]==2
    assert not prefixes
    assert locate("A train travels ...",["A = 1 = 2.","Second step.","Unseen."],model,True)["first_error"]==2
    assert prefixes==[["A = 1 = 2."],["A = 1 = 2.","Second step."]]
