"""Check explicitly stated arithmetic equalities on the currently visible solution prefix."""
import ast
from fractions import Fraction
import re


def value(text, bindings):
    text=text.strip().replace("−","-").replace("×","*").replace("÷","/")
    if not text or len(text)>512 or not re.fullmatch(r"[0-9A-Z()*/+\- \t]+",text):
        return None
    try:
        tree=ast.parse(text,mode="eval")
        if sum(1 for _ in ast.walk(tree))>128:
            return None

        def number(node):
            if isinstance(node,ast.Constant) and type(node.value) is int:
                result=Fraction(node.value)
            elif isinstance(node,ast.Name) and re.fullmatch(r"[A-Z]",node.id):
                result=bindings[node.id]
            elif isinstance(node,ast.UnaryOp) and isinstance(node.op,(ast.UAdd,ast.USub)):
                result=number(node.operand)
                if isinstance(node.op,ast.USub):
                    result=-result
            elif isinstance(node,ast.BinOp):
                left,right=number(node.left),number(node.right)
                if isinstance(node.op,ast.Add):result=left+right
                elif isinstance(node.op,ast.Sub):result=left-right
                elif isinstance(node.op,ast.Mult):result=left*right
                elif isinstance(node.op,ast.Div):result=left/right
                else:raise ValueError
            else:
                raise ValueError
            if max(result.numerator.bit_length(),result.denominator.bit_length())>512:
                raise ValueError
            return result
        return number(tree.body)
    except (SyntaxError,ValueError,KeyError,ZeroDivisionError,RecursionError):
        return None


# Keep decimal dots inside a candidate: integer-only evaluation will abstain on decimals.
islands=re.compile(r"(?<![A-Za-z0-9_])[A-Z0-9()=+.×÷*/−\- \t]+(?![A-Za-z0-9_])")
answer=re.compile(r"\b(?:the |final )?answer is\s*([+-]?\d+)\s*[.!]?\s*$",re.I)
quotes=re.compile(r'["“]([^"”]+)["”]')
unsupported=re.compile(r"[\^%√<>≈≠≤≥±∑∏∞|~&@\[\]{}]|\*\*|//|\d\s*:\s*\d")


class ArithmeticCheck:
    def __init__(self, question):
        self.target=value(question.strip().removesuffix("="),{})
        self.bindings={}

    def step(self,text):
        checked=[]; skipped=False
        # A rejected operator must not split an equation into a misleading valid suffix.
        if unsupported.search(text):
            return dict(status="unknown",checks=[])
        def compare(claim,a,b):
            checked.append(dict(claim=claim,left=str(a),right=str(b),agrees=a==b))

        for match in islands.finditer(text):
            segment=match.group().strip().removesuffix(".").strip()
            if "=" not in segment:continue
            terms=[t.strip() for t in segment.split("=")]
            values=[value(t,self.bindings) for t in terms]
            if re.fullmatch(r"[A-Z]",terms[0]) and values[0] is None and values[1] is not None:
                self.bindings[terms[0]]=values[1]
                # A definition supplies a value; alone it does not validate the step.
                terms,values=terms[1:],values[1:]
            if any(x is None for x in values):skipped=True
            for i in range(1,len(values)):
                if values[i-1] is not None and values[i] is not None:
                    compare(terms[i-1]+" = "+terms[i],values[i-1],values[i])
        # A stated rewriting of the question can be checked after reading this step's definitions.
        if re.search(r"\b(?:equation|expression)\b.*\b(?:written|rewritten|expressed) as\b",text,re.I):
            for quoted in quotes.findall(text):
                result=value(quoted,self.bindings)
                if self.target is None or result is None:skipped=True
                else:compare(quoted,self.target,result)
        final=answer.search(text)
        if final and self.target is not None:
            compare(final.group(),self.target,Fraction(final.group(1)))
        if any(not v["agrees"] for v in checked):status="conflict"
        elif checked and not skipped:status="consistent"
        else:status="unknown"
        return dict(status=status,checks=checked)


def decide(checks,probabilities,threshold):
    if len(checks)!=len(probabilities):
        raise ValueError("expected one step probability per check")
    for i,(check,p) in enumerate(zip(checks,probabilities,strict=True),1):
        if check["status"]=="conflict" or (check["status"]=="unknown" and p<threshold):
            return i
    return 0
