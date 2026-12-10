"""Calculate a single explicit arithmetic operation without calling a model."""

from decimal import Decimal, localcontext
from operator import add, mul, sub, truediv
import re

NUMBER = r"[+-]?(?:\d{1,12}(?:\.\d{1,12})?|\.\d{1,12})"
EXPRESSION = re.compile(
    rf"(?:what is\s+|calculate\s+|compute\s+)?"
    rf"(?P<left>{NUMBER})\s*"
    rf"(?P<operation>multiplied by|divided by|times|plus|minus|[+\-*/×÷])\s*"
    rf"(?P<right>{NUMBER})\s*[?!.]?"
    rf"(?:\s+(?:give|return|reply with)\s+(?:just\s+|only\s+)?"
    rf"(?:the\s+)?(?:number|answer|result|integer)[!.]?)?",
    re.IGNORECASE,
)
OPERATIONS = {
    "+": add, "plus": add, "-": sub, "minus": sub,
    "*": mul, "×": mul, "times": mul, "multiplied by": mul,
    "/": truediv, "÷": truediv, "divided by": truediv,
}


def calculate(prompt):
    match = EXPRESSION.fullmatch(prompt.strip())
    if not match:
        return None
    operation = OPERATIONS[match["operation"].lower()]
    left, right = Decimal(match["left"]), Decimal(match["right"])
    if operation is truediv and not right:
        return "Division by zero is undefined."
    with localcontext() as context:
        context.prec = 24 if operation is truediv else 48
        result = operation(left, right)
    if not result:
        return "0"
    text = format(result, "f")
    return text.rstrip("0").rstrip(".") if "." in text else text
