try:
    from prettytable import PrettyTable
except ModuleNotFoundError:

    class PrettyTable:
        def __init__(self, field_names):
            self.field_names = [str(name) for name in field_names]
            self.rows = []

        def add_row(self, row):
            self.rows.append([str(value) for value in row])

        def __str__(self):
            rows = [self.field_names, *self.rows]
            widths = [
                max(len(row[index]) for row in rows)
                for index in range(len(self.field_names))
            ]
            border = "+" + "+".join("-" * (width + 2) for width in widths) + "+"

            def render(row):
                return "| " + " | ".join(
                    value.ljust(widths[index])
                    for index, value in enumerate(row)
                ) + " |"

            rendered = [border, render(self.field_names), border]
            rendered.extend(render(row) for row in self.rows)
            rendered.append(border)
            return "\n".join(rendered)

        __repr__ = __str__

