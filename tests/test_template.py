import unittest

from promptforge.template import MissingVariableError, PromptTemplate


class PromptTemplateTests(unittest.TestCase):
    def test_render_substitutes_variables(self):
        template = PromptTemplate("Translate '{text}' to {language}.")
        rendered = template.render(text="hello", language="French")
        self.assertEqual(rendered, "Translate 'hello' to French.")

    def test_render_raises_on_missing_variable(self):
        template = PromptTemplate("Hello {name}.")
        with self.assertRaises(MissingVariableError):
            template.render()

    def test_variables_extracts_placeholder_names(self):
        template = PromptTemplate("{greeting}, {name}! {greeting} again.")
        self.assertEqual(template.variables(), {"greeting", "name"})

    def test_render_with_no_placeholders(self):
        template = PromptTemplate("static text")
        self.assertEqual(template.render(), "static text")


if __name__ == "__main__":
    unittest.main()
