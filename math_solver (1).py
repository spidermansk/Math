import ast
import math
import operator
import re
from flask import Flask, render_template_string, request

app = Flask(__name__)

# --- 1. Step-by-Step Math Engine ---
OPERATORS = {
    ast.Add: ("+", operator.add),
    ast.Sub: ("-", operator.sub),
    ast.Mult: ("*", operator.mul),
    ast.Div: ("/", operator.truediv),
    ast.FloorDiv: ("//", operator.floordiv),
    ast.Mod: ("%", operator.mod),
    ast.Pow: ("**", operator.pow),
}

UNARY_OPERATORS = {
    ast.UAdd: ("+", operator.pos),
    ast.USub: ("-", operator.neg),
}

CONSTANTS = {
    "pi": math.pi,
    "e": math.e,
}

FUNCTIONS = {
    "sqrt": (1, math.sqrt),
    "cbrt": (1, lambda x: math.copysign(abs(x) ** (1.0 / 3.0), x)),
    "sin": (1, math.sin),
    "cos": (1, math.cos),
    "tan": (1, math.tan),
    "asin": (1, math.asin),
    "acos": (1, math.acos),
    "atan": (1, math.atan),
    "sinh": (1, math.sinh),
    "cosh": (1, math.cosh),
    "tanh": (1, math.tanh),
    "radians": (1, math.radians),
    "degrees": (1, math.degrees),
    "abs": (1, abs),
    "log": (1, math.log10),
    "ln": (1, math.log),
    "log2": (1, math.log2),
    "exp": (1, math.exp),
    "factorial": (1, lambda x: math.factorial(int(x))),
    "comb": (2, lambda n, r: math.comb(int(n), int(r))),
    "perm": (2, lambda n, r: math.perm(int(n), int(r))),
    "gcd": (2, lambda a, b: math.gcd(int(a), int(b))),
    "lcm": (2, lambda a, b: math.lcm(int(a), int(b))),
}


class VariableSubstituter(ast.NodeTransformer):
    def __init__(self, values):
        self.values = values

    def visit_Name(self, node):
        if node.id in self.values:
            val = self.values[node.id]
            return ast.copy_location(ast.Constant(value=val), node)
        return node


def format_num(val):
    if isinstance(val, complex):
        real_p = format_num(val.real) if abs(val.real) > 1e-12 else ""
        imag_abs = abs(val.imag)
        imag_str = "" if abs(imag_abs - 1.0) < 1e-12 else format_num(imag_abs)
        sign = "+" if val.imag >= 0 else "-"
        if real_p:
            return f"{real_p} {sign} {imag_str}i"
        return f"{'-' if val.imag < 0 else ''}{imag_str}i"
    if isinstance(val, float):
        if math.isnan(val) or math.isinf(val):
            return str(val)
        if abs(val) < 1e-12:
            return "0"
        if val.is_integer():
            return str(int(val))
        return f"{val:.6f}".rstrip("0").rstrip(".")
    return str(val)


def is_num(node):
    return isinstance(node, ast.Constant) and isinstance(node.value, (int, float, complex))


def reduce_one_step(node):
    if isinstance(node, ast.Expression):
        new_body, desc, reduced = reduce_one_step(node.body)
        return ast.Expression(body=new_body), desc, reduced

    # Named constants like pi and e
    if isinstance(node, ast.Name):
        if node.id in CONSTANTS:
            val = CONSTANTS[node.id]
            desc = f"{node.id} = {format_num(val)}"
            return ast.Constant(value=val), desc, True
        raise ValueError(f"Unknown symbol or variable '{node.id}'.")

    # Function calls (1 or 2 arguments)
    if isinstance(node, ast.Call):
        if not isinstance(node.func, ast.Name) or node.func.id not in FUNCTIONS:
            fname = node.func.id if isinstance(node.func, ast.Name) else "function"
            raise ValueError(f"Unsupported function '{fname}'.")

        func_name = node.func.id
        expected_args, func = FUNCTIONS[func_name]
        if len(node.args) != expected_args:
            raise ValueError(f"{func_name}() expects {expected_args} argument(s).")

        new_args = list(node.args)
        for i, arg in enumerate(new_args):
            if not is_num(arg):
                reduced_arg, desc, reduced = reduce_one_step(arg)
                if reduced:
                    new_args[i] = reduced_arg
                    return (
                        ast.Call(func=node.func, args=new_args, keywords=[]),
                        desc,
                        True,
                    )

        vals = [a.value for a in new_args]
        try:
            res = func(*vals)
        except ValueError as e:
            if func_name == "sqrt" and len(vals) == 1 and vals[0] < 0:
                res = complex(0, math.sqrt(abs(vals[0])))
            else:
                raise ValueError(f"Domain error in {func_name}({', '.join(format_num(v) for v in vals)}): {e}")

        args_formatted = ", ".join(format_num(v) for v in vals)
        desc = f"{func_name}({args_formatted}) = {format_num(res)}"
        return ast.Constant(value=res), desc, True

    # Unary operations like -5
    if isinstance(node, ast.UnaryOp) and type(node.op) in UNARY_OPERATORS:
        if not is_num(node.operand):
            new_operand, desc, reduced = reduce_one_step(node.operand)
            if reduced:
                return ast.UnaryOp(op=node.op, operand=new_operand), desc, True
        sym, func = UNARY_OPERATORS[type(node.op)]
        res = func(node.operand.value)
        desc = f"{sym}{format_num(node.operand.value)} = {format_num(res)}"
        return ast.Constant(value=res), desc, True

    # Binary operations (+, -, *, /, **)
    if isinstance(node, ast.BinOp) and type(node.op) in OPERATORS:
        if not is_num(node.left):
            new_left, desc, reduced = reduce_one_step(node.left)
            if reduced:
                return (
                    ast.BinOp(left=new_left, op=node.op, right=node.right),
                    desc,
                    True,
                )

        if not is_num(node.right):
            new_right, desc, reduced = reduce_one_step(node.right)
            if reduced:
                return (
                    ast.BinOp(left=node.left, op=node.op, right=new_right),
                    desc,
                    True,
                )

        left_val = node.left.value
        right_val = node.right.value
        sym, func = OPERATORS[type(node.op)]
        if sym in ("/", "//", "%") and right_val == 0:
            raise ValueError("Division by zero is undefined.")
        res = func(left_val, right_val)
        desc = f"{format_num(left_val)} {sym} {format_num(right_val)} = {format_num(res)}"
        return ast.Constant(value=res), desc, True

    return node, "", False


def format_ast_state(tree):
    if is_num(tree.body):
        return format_num(tree.body.value)
    return ast.unparse(tree)


def evaluate_steps(expression, var_map=None):
    steps = []
    cleaned_expr = expression.replace("^", "**")
    try:
        tree = ast.parse(cleaned_expr, mode="eval")
    except SyntaxError:
        return None, None, None, "Invalid mathematical expression. Check parentheses and operators (use * for multiplication)."

    if var_map:
        tree = VariableSubstituter(var_map).visit(tree)
        ast.fix_missing_locations(tree)

    initial_expr = format_ast_state(tree)

    step_num = 1
    while True:
        try:
            tree, desc, reduced = reduce_one_step(tree)
        except Exception as e:
            return initial_expr, None, None, f"Math error: {e}"

        if not reduced:
            break

        steps.append(
            {
                "num": step_num,
                "action": desc,
                "state": format_ast_state(tree),
            }
        )
        step_num += 1

    if not is_num(tree.body):
        return (
            initial_expr,
            None,
            None,
            "Unsupported symbol or operation. Check your variables.",
        )

    return initial_expr, steps, format_num(tree.body.value), None


# --- 2. Primary, High School & College Formulas Library ---
FORMULAS = [
    # ==========================================
    # PRIMARY SCHOOL ALGEBRA & ARITHMETIC
    # ==========================================
    {"category": "Primary School Algebra", "id": "prim_one_step_add", "name": "Solve x + a = b (Find x)", "formula": "b - a", "vars": ["a", "b"]},
    {"category": "Primary School Algebra", "id": "prim_one_step_sub", "name": "Solve x - a = b (Find x)", "formula": "b + a", "vars": ["a", "b"]},
    {"category": "Primary School Algebra", "id": "prim_one_step_mul", "name": "Solve a * x = b (Find x)", "formula": "b / a", "vars": ["a", "b"]},
    {"category": "Primary School Algebra", "id": "prim_one_step_div", "name": "Solve x / a = b (Find x)", "formula": "b * a", "vars": ["a", "b"]},
    {"category": "Primary School Algebra", "id": "prim_two_step", "name": "Two-Step Equation: a*x + b = c (Find x)", "formula": "(c - b) / a", "vars": ["a", "b", "c"]},
    {"category": "Primary School Algebra", "id": "prim_proportion", "name": "Proportion: a/b = x/d (Find x)", "formula": "(a * d) / b", "vars": ["a", "b", "d"]},
    {"category": "Primary School Algebra", "id": "prim_percent_of", "name": "Percentage of a Number (p% of N)", "formula": "(p / 100) * N", "vars": ["p", "N"]},
    {"category": "Primary School Algebra", "id": "prim_percent_change", "name": "Percentage Change (%)", "formula": "((new_val - old_val) / old_val) * 100", "vars": ["old_val", "new_val"]},
    {"category": "Primary School Algebra", "id": "prim_unit_rate", "name": "Unit Rate / Average Speed (d / t)", "formula": "d / t", "vars": ["d", "t"]},
    {"category": "Primary School Algebra", "id": "prim_distance", "name": "Distance Formula (d = r * t)", "formula": "r * t", "vars": ["r", "t"]},
    {"category": "Primary School Algebra", "id": "prim_mean_3", "name": "Average (Mean) of 3 Numbers", "formula": "(a + b + c) / 3", "vars": ["a", "b", "c"]},
    {"category": "Primary School Algebra", "id": "prim_mean_4", "name": "Average (Mean) of 4 Numbers", "formula": "(a + b + c + d) / 4", "vars": ["a", "b", "c", "d"]},
    {"category": "Primary School Algebra", "id": "prim_distributive", "name": "Distributive Property: a * (b + c)", "formula": "a * b + a * c", "vars": ["a", "b", "c"]},
    {"category": "Primary School Algebra", "id": "prim_gcd", "name": "Greatest Common Divisor (GCD)", "formula": "gcd(a, b)", "vars": ["a", "b"]},
    {"category": "Primary School Algebra", "id": "prim_lcm", "name": "Least Common Multiple (LCM)", "formula": "lcm(a, b)", "vars": ["a", "b"]},
    {"category": "Primary School Algebra", "id": "prim_rect_perim", "name": "Perimeter of a Rectangle", "formula": "2 * (l + w)", "vars": ["l", "w"]},
    {"category": "Primary School Algebra", "id": "prim_rect_area", "name": "Area of a Rectangle", "formula": "l * w", "vars": ["l", "w"]},

    # ==========================================
    # HIGH SCHOOL ALGEBRA I & II
    # ==========================================
    {"category": "High School Algebra", "id": "hs_linear_both_sides", "name": "Linear Equation: a*x + b = c*x + d (Find x)", "formula": "(d - b) / (a - c)", "vars": ["a", "b", "c", "d"]},
    {"category": "High School Algebra", "id": "hs_slope", "name": "Slope Between Two Points (m)", "formula": "(y2 - y1) / (x2 - x1)", "vars": ["x1", "y1", "x2", "y2"]},
    {"category": "High School Algebra", "id": "hs_slope_intercept", "name": "Slope-Intercept Form (y = m*x + b)", "formula": "m * x + b", "vars": ["m", "x", "b"]},
    {"category": "High School Algebra", "id": "hs_point_slope", "name": "Point-Slope Form (y = y1 + m*(x - x1))", "formula": "y1 + m * (x - x1)", "vars": ["x1", "y1", "m", "x"]},
    {"category": "High School Algebra", "id": "hs_distance_2d", "name": "2D Distance Between Two Points", "formula": "sqrt((x2 - x1)**2 + (y2 - y1)**2)", "vars": ["x1", "y1", "x2", "y2"]},
    {"category": "High School Algebra", "id": "hs_midpoint", "name": "Midpoint (Single Coordinate)", "formula": "(x1 + x2) / 2", "vars": ["x1", "x2"]},
    {"category": "High School Algebra", "id": "hs_quadratic_plus", "name": "Quadratic Formula (+ Root)", "formula": "(-b + sqrt(b**2 - 4*a*c)) / (2*a)", "vars": ["a", "b", "c"]},
    {"category": "High School Algebra", "id": "hs_quadratic_minus", "name": "Quadratic Formula (- Root)", "formula": "(-b - sqrt(b**2 - 4*a*c)) / (2*a)", "vars": ["a", "b", "c"]},
    {"category": "High School Algebra", "id": "hs_discriminant", "name": "Quadratic Discriminant (b^2 - 4ac)", "formula": "b**2 - 4*a*c", "vars": ["a", "b", "c"]},
    {"category": "High School Algebra", "id": "hs_vertex_x", "name": "Parabola Vertex (x = -b / 2a)", "formula": "-b / (2*a)", "vars": ["a", "b"]},
    {"category": "High School Algebra", "id": "hs_vertex_y", "name": "Parabola Vertex (y-value at vertex)", "formula": "c - (b**2) / (4*a)", "vars": ["a", "b", "c"]},
    {"category": "High School Algebra", "id": "hs_vertex_form", "name": "Quadratic Vertex Form: a*(x - h)^2 + k", "formula": "a * (x - h)**2 + k", "vars": ["a", "x", "h", "k"]},
    {"category": "High School Algebra", "id": "hs_vieta_sum", "name": "Vieta's Formula: Sum of Roots (-b/a)", "formula": "-b / a", "vars": ["a", "b"]},
    {"category": "High School Algebra", "id": "hs_vieta_prod", "name": "Vieta's Formula: Product of Roots (c/a)", "formula": "c / a", "vars": ["a", "c"]},
    {"category": "High School Algebra", "id": "hs_diff_squares", "name": "Difference of Squares: a^2 - b^2", "formula": "(a - b) * (a + b)", "vars": ["a", "b"]},
    {"category": "High School Algebra", "id": "hs_square_sum", "name": "Perfect Square Trinomial: (a + b)^2", "formula": "a**2 + 2*a*b + b**2", "vars": ["a", "b"]},
    {"category": "High School Algebra", "id": "hs_square_diff", "name": "Perfect Square Trinomial: (a - b)^2", "formula": "a**2 - 2*a*b + b**2", "vars": ["a", "b"]},
    {"category": "High School Algebra", "id": "hs_sum_cubes", "name": "Sum of Cubes: a^3 + b^3", "formula": "(a + b) * (a**2 - a*b + b**2)", "vars": ["a", "b"]},
    {"category": "High School Algebra", "id": "hs_diff_cubes", "name": "Difference of Cubes: a^3 - b^3", "formula": "(a - b) * (a**2 + a*b + b**2)", "vars": ["a", "b"]},
    {"category": "High School Algebra", "id": "hs_cube_binomial", "name": "Binomial Cube: (a + b)^3", "formula": "a**3 + 3*(a**2)*b + 3*a*(b**2) + b**3", "vars": ["a", "b"]},
    {"category": "High School Algebra", "id": "hs_trinomial_square", "name": "Square of a Trinomial: (a + b + c)^2", "formula": "a**2 + b**2 + c**2 + 2*a*b + 2*b*c + 2*a*c", "vars": ["a", "b", "c"]},
    {"category": "High School Algebra", "id": "hs_change_of_base", "name": "Logarithm Change of Base: log_b(x)", "formula": "ln(x) / ln(b)", "vars": ["x", "b"]},
    {"category": "High School Algebra", "id": "hs_exp_growth", "name": "Exponential Growth / Decay", "formula": "P * (1 + r)**t", "vars": ["P", "r", "t"]},
    {"category": "High School Algebra", "id": "hs_half_life", "name": "Half-Life Exponential Decay", "formula": "N0 * (0.5)**(t / h)", "vars": ["N0", "t", "h"]},
    {"category": "High School Algebra", "id": "hs_direct_var", "name": "Direct Variation (y = k * x)", "formula": "k * x", "vars": ["k", "x"]},
    {"category": "High School Algebra", "id": "hs_inverse_var", "name": "Inverse Variation (y = k / x)", "formula": "k / x", "vars": ["k", "x"]},
    {"category": "High School Algebra", "id": "hs_joint_var", "name": "Joint Variation (z = k * x * y)", "formula": "k * x * y", "vars": ["k", "x", "y"]},
    {"category": "High School Algebra", "id": "hs_work_together", "name": "Combined Work Time: 1/t = 1/a + 1/b", "formula": "(a * b) / (a + b)", "vars": ["a", "b"]},

    # ==========================================
    # COLLEGE ALGEBRA & LINEAR ALGEBRA
    # ==========================================
    {"category": "College Algebra & Linear Algebra", "id": "col_cramer_x", "name": "Cramer's Rule (2x2 System, Find x)", "formula": "(e*d - b*f) / (a*d - b*c)", "vars": ["a", "b", "c", "d", "e", "f"]},
    {"category": "College Algebra & Linear Algebra", "id": "col_cramer_y", "name": "Cramer's Rule (2x2 System, Find y)", "formula": "(a*f - e*c) / (a*d - b*c)", "vars": ["a", "b", "c", "d", "e", "f"]},
    {"category": "College Algebra & Linear Algebra", "id": "col_det_2x2", "name": "2x2 Matrix Determinant", "formula": "a*d - b*c", "vars": ["a", "b", "c", "d"]},
    {"category": "College Algebra & Linear Algebra", "id": "col_det_3x3", "name": "3x3 Matrix Determinant", "formula": "a*(e*i - f*h) - b*(d*i - f*g) + c*(d*h - e*g)", "vars": ["a", "b", "c", "d", "e", "f", "g", "h", "i"]},
    {"category": "College Algebra & Linear Algebra", "id": "col_complex_mod", "name": "Complex Number Modulus |a + bi|", "formula": "sqrt(a**2 + b**2)", "vars": ["a", "b"]},
    {"category": "College Algebra & Linear Algebra", "id": "col_complex_arg", "name": "Complex Number Argument arg(a + bi) (rad)", "formula": "atan(b / a)", "vars": ["a", "b"]},
    {"category": "College Algebra & Linear Algebra", "id": "col_complex_mult_real", "name": "Complex Multiplication Real Part: (a+bi)(c+di)", "formula": "a*c - b*d", "vars": ["a", "b", "c", "d"]},
    {"category": "College Algebra & Linear Algebra", "id": "col_complex_mult_imag", "name": "Complex Multiplication Imag Part: (a+bi)(c+di)", "formula": "a*d + b*c", "vars": ["a", "b", "c", "d"]},
    {"category": "College Algebra & Linear Algebra", "id": "col_complex_div_real", "name": "Complex Division Real Part: (a+bi)/(c+di)", "formula": "(a*c + b*d) / (c**2 + d**2)", "vars": ["a", "b", "c", "d"]},
    {"category": "College Algebra & Linear Algebra", "id": "col_complex_div_imag", "name": "Complex Division Imag Part: (a+bi)/(c+di)", "formula": "(b*c - a*d) / (c**2 + d**2)", "vars": ["a", "b", "c", "d"]},
    {"category": "College Algebra & Linear Algebra", "id": "col_binom_term", "name": "Binomial Expansion Term: nCk * a^(n-k) * b^k", "formula": "comb(n, k) * (a**(n - k)) * (b**k)", "vars": ["n", "k", "a", "b"]},
    {"category": "College Algebra & Linear Algebra", "id": "col_rational_asymp", "name": "Horizontal Asymptote Ratio (a*x^n / b*x^n)", "formula": "a / b", "vars": ["a", "b"]},
    {"category": "College Algebra & Linear Algebra", "id": "col_diff_quotient", "name": "Difference Quotient: (f(x+h) - f(x)) / h", "formula": "(fxh - fx) / h", "vars": ["fxh", "fx", "h"]},
    {"category": "College Algebra & Linear Algebra", "id": "col_logistic_growth", "name": "Logistic Growth Model: L / (1 + C*e^(-k*t))", "formula": "L / (1 + C * exp(-k * t))", "vars": ["L", "C", "k", "t"]},
    {"category": "College Algebra & Linear Algebra", "id": "col_newton_cooling", "name": "Newton's Law of Cooling: Ts + (T0 - Ts)*e^(-k*t)", "formula": "Ts + (T0 - Ts) * exp(-k * t)", "vars": ["Ts", "T0", "k", "t"]},
    {"category": "College Algebra & Linear Algebra", "id": "col_ellipse_ecc", "name": "Ellipse Eccentricity (e = sqrt(1 - b^2/a^2))", "formula": "sqrt(1 - (b**2)/(a**2))", "vars": ["a", "b"]},
    {"category": "College Algebra & Linear Algebra", "id": "col_hyperbola_ecc", "name": "Hyperbola Eccentricity (e = sqrt(1 + b^2/a^2))", "formula": "sqrt(1 + (b**2)/(a**2))", "vars": ["a", "b"]},
    {"category": "College Algebra & Linear Algebra", "id": "col_point_line_dist", "name": "Distance from Point (x0,y0) to Line Ax+By+C=0", "formula": "abs(A*x0 + B*y0 + C) / sqrt(A**2 + B**2)", "vars": ["A", "B", "C", "x0", "y0"]},
    {"category": "College Algebra & Linear Algebra", "id": "col_dot_product_2d", "name": "2D Vector Dot Product", "formula": "x1*x2 + y1*y2", "vars": ["x1", "y1", "x2", "y2"]},
    {"category": "College Algebra & Linear Algebra", "id": "col_dot_product_3d", "name": "3D Vector Dot Product", "formula": "x1*x2 + y1*y2 + z1*z2", "vars": ["x1", "y1", "z1", "x2", "y2", "z2"]},
    {"category": "College Algebra & Linear Algebra", "id": "col_vector_mag_3d", "name": "3D Vector Magnitude", "formula": "sqrt(x**2 + y**2 + z**2)", "vars": ["x", "y", "z"]},

    # ==========================================
    # SEQUENCES & SERIES
    # ==========================================
    {"category": "Sequences & Series", "id": "arith_nth", "name": "Arithmetic Sequence (nth Term)", "formula": "a1 + (n - 1) * d", "vars": ["a1", "n", "d"]},
    {"category": "Sequences & Series", "id": "arith_sum", "name": "Arithmetic Series (Sum of n Terms)", "formula": "(n / 2) * (2*a1 + (n - 1)*d)", "vars": ["a1", "n", "d"]},
    {"category": "Sequences & Series", "id": "geom_nth", "name": "Geometric Sequence (nth Term)", "formula": "a1 * r**(n - 1)", "vars": ["a1", "r", "n"]},
    {"category": "Sequences & Series", "id": "geom_sum", "name": "Geometric Series (Finite Sum)", "formula": "a1 * (1 - r**n) / (1 - r)", "vars": ["a1", "r", "n"]},
    {"category": "Sequences & Series", "id": "geom_inf_sum", "name": "Infinite Geometric Series (|r| < 1)", "formula": "a1 / (1 - r)", "vars": ["a1", "r"]},
    {"category": "Sequences & Series", "id": "sum_first_n", "name": "Sum of First n Natural Numbers", "formula": "n * (n + 1) / 2", "vars": ["n"]},
    {"category": "Sequences & Series", "id": "sum_squares_n", "name": "Sum of First n Squares", "formula": "n * (n + 1) * (2*n + 1) / 6", "vars": ["n"]},
    {"category": "Sequences & Series", "id": "sum_cubes_n", "name": "Sum of First n Cubes", "formula": "(n * (n + 1) / 2)**2", "vars": ["n"]},

    # ==========================================
    # GEOMETRY (2D & 3D)
    # ==========================================
    {"category": "Geometry", "id": "pythagorean_c", "name": "Pythagorean Theorem (Hypotenuse c)", "formula": "sqrt(a**2 + b**2)", "vars": ["a", "b"]},
    {"category": "Geometry", "id": "pythagorean_a", "name": "Pythagorean Theorem (Leg a)", "formula": "sqrt(c**2 - b**2)", "vars": ["c", "b"]},
    {"category": "Geometry", "id": "triangle_area", "name": "Area of a Triangle (Base & Height)", "formula": "0.5 * b * h", "vars": ["b", "h"]},
    {"category": "Geometry", "id": "herons_area", "name": "Heron's Formula (Triangle Area)", "formula": "sqrt(((a+b+c)/2)*(((a+b+c)/2)-a)*(((a+b+c)/2)-b)*(((a+b+c)/2)-c))", "vars": ["a", "b", "c"]},
    {"category": "Geometry", "id": "trapezoid_area", "name": "Area of a Trapezoid", "formula": "0.5 * (b1 + b2) * h", "vars": ["b1", "b2", "h"]},
    {"category": "Geometry", "id": "circle_area", "name": "Area of a Circle", "formula": "pi * r**2", "vars": ["r"]},
    {"category": "Geometry", "id": "circle_circumference", "name": "Circumference of a Circle", "formula": "2 * pi * r", "vars": ["r"]},
    {"category": "Geometry", "id": "sector_area", "name": "Area of a Circular Sector (Radians)", "formula": "0.5 * r**2 * theta", "vars": ["r", "theta"]},
    {"category": "Geometry", "id": "sphere_volume", "name": "Volume of a Sphere", "formula": "(4 / 3) * pi * r**3", "vars": ["r"]},
    {"category": "Geometry", "id": "sphere_surface", "name": "Surface Area of a Sphere", "formula": "4 * pi * r**2", "vars": ["r"]},
    {"category": "Geometry", "id": "cylinder_volume", "name": "Volume of a Cylinder", "formula": "pi * r**2 * h", "vars": ["r", "h"]},
    {"category": "Geometry", "id": "cylinder_surface", "name": "Surface Area of a Cylinder", "formula": "2 * pi * r * (r + h)", "vars": ["r", "h"]},
    {"category": "Geometry", "id": "cone_volume", "name": "Volume of a Cone", "formula": "(1 / 3) * pi * r**2 * h", "vars": ["r", "h"]},

    # ==========================================
    # TRIGONOMETRY
    # ==========================================
    {"category": "Trigonometry", "id": "law_of_cosines_side", "name": "Law of Cosines (Side c, Angle C in Radians)", "formula": "sqrt(a**2 + b**2 - 2*a*b*cos(C))", "vars": ["a", "b", "C"]},
    {"category": "Trigonometry", "id": "law_of_cosines_angle", "name": "Law of Cosines (Angle C in Radians)", "formula": "acos((a**2 + b**2 - c**2) / (2*a*b))", "vars": ["a", "b", "c"]},
    {"category": "Trigonometry", "id": "trig_triangle_area", "name": "Triangle Area (SAS, Angle C in Radians)", "formula": "0.5 * a * b * sin(C)", "vars": ["a", "b", "C"]},
    {"category": "Trigonometry", "id": "deg_to_rad", "name": "Degrees to Radians", "formula": "deg * pi / 180", "vars": ["deg"]},
    {"category": "Trigonometry", "id": "rad_to_deg", "name": "Radians to Degrees", "formula": "rad * 180 / pi", "vars": ["rad"]},

    # ==========================================
    # CALCULUS
    # ==========================================
    {"category": "Calculus", "id": "average_rate", "name": "Average Rate of Change (Secant Slope)", "formula": "(fb - fa) / (b - a)", "vars": ["fa", "fb", "a", "b"]},
    {"category": "Calculus", "id": "simpsons_rule", "name": "Simpson's Rule (Integral Approximation)", "formula": "((b - a) / 6) * (fa + 4*fm + fb)", "vars": ["a", "b", "fa", "fm", "fb"]},
    {"category": "Calculus", "id": "trapezoidal_rule", "name": "Trapezoidal Rule (Single Subinterval)", "formula": "((b - a) / 2) * (fa + fb)", "vars": ["a", "b", "fa", "fb"]},
    {"category": "Calculus", "id": "taylor_exp", "name": "Taylor Polynomial (e^x, Degree 4)", "formula": "1 + x + (x**2)/2 + (x**3)/6 + (x**4)/24", "vars": ["x"]},
    {"category": "Calculus", "id": "taylor_sin", "name": "Taylor Polynomial (sin(x), Degree 5)", "formula": "x - (x**3)/6 + (x**5)/120", "vars": ["x"]},

    # ==========================================
    # STATISTICS & PROBABILITY
    # ==========================================
    {"category": "Statistics & Probability", "id": "z_score", "name": "Standard Score (Z-Score)", "formula": "(x - mu) / sigma", "vars": ["x", "mu", "sigma"]},
    {"category": "Statistics & Probability", "id": "standard_error", "name": "Standard Error of the Mean", "formula": "sigma / sqrt(n)", "vars": ["sigma", "n"]},
    {"category": "Statistics & Probability", "id": "combinations", "name": "Combinations (nCr)", "formula": "comb(n, r)", "vars": ["n", "r"]},
    {"category": "Statistics & Probability", "id": "permutations", "name": "Permutations (nPr)", "formula": "perm(n, r)", "vars": ["n", "r"]},
    {"category": "Statistics & Probability", "id": "binomial_prob", "name": "Binomial Probability P(X = k)", "formula": "comb(n, k) * (p**k) * ((1 - p)**(n - k))", "vars": ["n", "k", "p"]},
    {"category": "Statistics & Probability", "id": "poisson_prob", "name": "Poisson Probability P(X = k)", "formula": "(lam**k * exp(-lam)) / factorial(k)", "vars": ["lam", "k"]},
    {"category": "Statistics & Probability", "id": "normal_pdf", "name": "Normal Distribution PDF f(x)", "formula": "(1 / (sigma * sqrt(2 * pi))) * exp(-0.5 * ((x - mu) / sigma)**2)", "vars": ["x", "mu", "sigma"]},
    {"category": "Statistics & Probability", "id": "bayes_theorem", "name": "Bayes' Theorem P(A|B)", "formula": "(P_B_given_A * P_A) / P_B", "vars": ["P_B_given_A", "P_A", "P_B"]},

    # ==========================================
    # FINANCIAL MATH
    # ==========================================
    {"category": "Financial Math", "id": "simple_interest", "name": "Simple Interest", "formula": "P * r * t", "vars": ["P", "r", "t"]},
    {"category": "Financial Math", "id": "compound_interest", "name": "Compound Interest (Future Value)", "formula": "P * (1 + r/n)**(n*t)", "vars": ["P", "r", "n", "t"]},
    {"category": "Financial Math", "id": "continuous_compound", "name": "Continuous Compounding (Pert)", "formula": "P * exp(r * t)", "vars": ["P", "r", "t"]},
]


def extract_variables(formula_str):
    """Detects variable names while ignoring built-in functions and constants."""
    tokens = re.findall(r"[a-zA-Z_][a-zA-Z0-9_]*", formula_str)
    seen = []
    for t in tokens:
        if t not in FUNCTIONS and t not in CONSTANTS and t not in seen:
            seen.append(t)
    return seen


# --- 3. Web GUI (HTML/CSS/JS) ---
HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Primary, High School & College Step-by-Step Math Solver</title>
    <style>
        body { font-family: system-ui, -apple-system, sans-serif; background: #f4f6f9; color: #1e293b; margin: 0; padding: 20px; }
        .container { max-width: 980px; margin: auto; display: grid; grid-template-columns: 1fr 1fr; gap: 20px; }
        @media (max-width: 768px) { .container { grid-template-columns: 1fr; } }
        .card { background: white; padding: 20px; border-radius: 10px; box-shadow: 0 2px 8px rgba(0,0,0,0.06); }
        h1 { grid-column: 1 / -1; margin-top: 0; color: #0f172a; }
        h2 { margin-top: 0; font-size: 1.2rem; border-bottom: 2px solid #e2e8f0; padding-bottom: 8px; }
        label { display: block; font-weight: 600; margin-top: 12px; font-size: 0.9rem; }
        input, select { width: 100%; padding: 8px 10px; margin-top: 4px; border: 1px solid #cbd5e1; border-radius: 6px; box-sizing: border-box; font-size: 1rem; }
        button { margin-top: 16px; width: 100%; padding: 10px; background: #2563eb; color: white; border: none; border-radius: 6px; font-weight: 600; cursor: pointer; font-size: 1rem; }
        button:hover { background: #1d4ed8; }
        .btn-secondary { background: #059669; }
        .btn-secondary:hover { background: #047857; }
        .var-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(110px, 1fr)); gap: 10px; margin-top: 10px; }
        .result-box { grid-column: 1 / -1; background: #ffffff; border-left: 5px solid #2563eb; }
        .step { padding: 10px; border-bottom: 1px solid #f1f5f9; }
        .step-action { font-weight: 600; color: #2563eb; }
        .step-state { font-family: monospace; background: #f8fafc; padding: 4px 8px; border-radius: 4px; display: inline-block; margin-top: 4px; }
        .final-answer { font-size: 1.4rem; font-weight: bold; color: #059669; margin-top: 15px; }
        .error { color: #dc2626; font-weight: bold; }
        .hint { font-size: 0.8rem; color: #64748b; margin-top: 4px; line-height: 1.4; }
    </style>
</head>
<body>

<div class="container">
    <h1>Primary, High School & College Math Solver</h1>

    <div class="card">
        <h2>1. Solve a Problem</h2>
        <form method="POST">
            <input type="hidden" name="action" value="solve">
            <label for="formula_select">Select Formula ({{ formulas|length }} Available):</label>
            <select id="formula_select" name="formula_id" onchange="renderVariables()">
                <option value="custom_direct" {% if selected_id == 'custom_direct' %}selected{% endif %}>-- Direct Expression (Free Calculator) --</option>
                {% for category, items in formulas|groupby('category') %}
                    <optgroup label="{{ category }}">
                        {% for f in items %}
                            <option value="{{ f.id }}" {% if selected_id == f.id %}selected{% endif %}>{{ f.name }}</option>
                        {% endfor %}
                    </optgroup>
                {% endfor %}
            </select>

            <div id="direct_input_div">
                <label for="direct_expr">Math Expression:</label>
                <input type="text" id="direct_expr" name="direct_expr" value="{{ direct_expr }}" placeholder="e.g., comb(10, 3) + sqrt(144) * sin(pi/2)">
                <div class="hint">
                    <strong>Constants:</strong> pi, e<br>
                    <strong>Functions:</strong> sqrt, cbrt, sin, cos, tan, asin, acos, atan, sinh, cosh, tanh, log, ln, log2, exp, abs, factorial, comb(n,r), perm(n,r), gcd(a,b), lcm(a,b)
                </div>
            </div>

            <div id="formula_display" style="display:none; margin-top:12px;">
                <strong>Formula:</strong> <code id="formula_code" style="background:#f1f5f9; padding:3px 6px; border-radius:4px;"></code>
                <div class="var-grid" id="var_inputs"></div>
            </div>

            <button type="submit">Calculate Step-by-Step</button>
        </form>
    </div>

    <div class="card">
        <h2>2. Add Custom Formula</h2>
        <form method="POST">
            <input type="hidden" name="action" value="add_formula">
            <label for="new_category">Category:</label>
            <input type="text" id="new_category" name="new_category" value="Custom Formulas" required>

            <label for="new_name">Formula Name:</label>
            <input type="text" id="new_name" name="new_name" required placeholder="e.g., Kinetic Energy">

            <label for="new_formula">Formula (use letters for variables):</label>
            <input type="text" id="new_formula" name="new_formula" required placeholder="e.g., 0.5 * m * v**2">
            <div class="hint">Variables are detected automatically (<code>pi</code> and <code>e</code> are treated as constants). Use <b>*</b> for multiplication (e.g., <code>2*x</code>).</div>

            <button type="submit" class="btn-secondary">Save Formula to List</button>
        </form>
    </div>

    {% if steps or error %}
    <div class="card result-box">
        <h2>Solution Breakdown</h2>
        {% if error %}
            <p class="error">{{ error }}</p>
        {% else %}
            <p><strong>Starting Expression:</strong> <code>{{ initial_expr }}</code></p>
            {% for step in steps %}
                <div class="step">
                    <div class="step-action">Step {{ step.num }}: {{ step.action }}</div>
                    <div class="step-state">&rarr; {{ step.state }}</div>
                </div>
            {% endfor %}
            <div class="final-answer">Final Answer: {{ final_answer }}</div>
        {% endif %}
    </div>
    {% endif %}
</div>

<script>
    const FORMULAS = {{ formulas | tojson }};
    const SAVED_VARS = {{ var_values | tojson }};

    function renderVariables() {
        const select = document.getElementById("formula_select");
        const selectedId = select.value;
        const directDiv = document.getElementById("direct_input_div");
        const formulaDisplay = document.getElementById("formula_display");
        const formulaCode = document.getElementById("formula_code");
        const varInputs = document.getElementById("var_inputs");

        varInputs.innerHTML = "";

        if (selectedId === "custom_direct") {
            directDiv.style.display = "block";
            formulaDisplay.style.display = "none";
        } else {
            directDiv.style.display = "none";
            formulaDisplay.style.display = "block";

            const found = FORMULAS.find(f => f.id === selectedId);
            if (found) {
                formulaCode.textContent = found.formula;
                found.vars.forEach(v => {
                    const wrapper = document.createElement("div");
                    const label = document.createElement("label");
                    label.textContent = v + " =";
                    const input = document.createElement("input");
                    input.type = "number";
                    input.step = "any";
                    input.name = "var_" + v;
                    input.required = true;
                    input.value = SAVED_VARS[v] !== undefined ? SAVED_VARS[v] : "";
                    wrapper.appendChild(label);
                    wrapper.appendChild(input);
                    varInputs.appendChild(wrapper);
                });
            }
        }
    }

    window.onload = renderVariables;
</script>

</body>
</html>
"""


# --- 4. Flask Routes ---
@app.route("/", methods=["GET", "POST"])
def index():
    selected_id = "custom_direct"
    direct_expr = ""
    var_values = {}
    steps = None
    final_answer = None
    initial_expr = ""
    error = None

    if request.method == "POST":
        action = request.form.get("action")

        if action == "add_formula":
            category = request.form.get("new_category", "Custom Formulas").strip() or "Custom Formulas"
            name = request.form.get("new_name", "").strip()
            formula_str = request.form.get("new_formula", "").strip()
            if name and formula_str:
                new_id = re.sub(r"[^a-z0-9_]", "_", name.lower())
                detected_vars = extract_variables(formula_str)
                FORMULAS.append(
                    {
                        "category": category,
                        "id": new_id,
                        "name": name,
                        "formula": formula_str,
                        "vars": detected_vars,
                    }
                )
                selected_id = new_id

        elif action == "solve":
            selected_id = request.form.get("formula_id", "custom_direct")

            if selected_id == "custom_direct":
                direct_expr = request.form.get("direct_expr", "").strip()
                if direct_expr:
                    initial_expr, steps, final_answer, error = evaluate_steps(direct_expr)
                else:
                    error = "Please enter a mathematical expression."
            else:
                found = next(
                    (f for f in FORMULAS if f["id"] == selected_id), None
                )
                if found:
                    var_map = {}
                    missing = False
                    for v in found["vars"]:
                        raw_val = request.form.get(f"var_{v}", "").strip()
                        var_values[v] = raw_val
                        if raw_val == "":
                            missing = True
                        else:
                            try:
                                num_val = float(raw_val)
                                if num_val.is_integer():
                                    num_val = int(num_val)
                                var_map[v] = num_val
                            except ValueError:
                                error = f"Invalid number for variable '{v}'."
                                missing = True
                                break

                    if not missing and not error:
                        initial_expr, steps, final_answer, error = evaluate_steps(
                            found["formula"], var_map
                        )
                    elif not error:
                        error = "Please enter values for all variables."

    return render_template_string(
        HTML_TEMPLATE,
        formulas=FORMULAS,
        selected_id=selected_id,
        direct_expr=direct_expr,
        var_values=var_values,
        steps=steps,
        final_answer=final_answer,
        initial_expr=initial_expr,
        error=error,
    )


if __name__ == "__main__":
    app.run(debug=True)
