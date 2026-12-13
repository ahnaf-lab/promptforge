from promptforge.prompt_spec import FewShotExample, PromptSpec


def _spec() -> PromptSpec:
    return PromptSpec(
        instructions=("Be polite.", "Answer briefly."),
        task_template="Input: {text}\nOutput:",
        examples=(FewShotExample(input="Hi", output="Hello!"),),
    )


def test_render_text_includes_instructions_examples_and_task():
    spec = _spec()
    text = spec.render_text()
    assert "Be polite." in text
    assert "Answer briefly." in text
    assert "Input: Hi" in text
    assert "Output: Hello!" in text
    assert text.endswith("Input: {text}\nOutput:")


def test_render_fills_task_template_placeholders():
    spec = _spec()
    rendered = spec.render(text="How are you?")
    assert "Input: How are you?" in rendered
    assert "{text}" not in rendered


def test_render_text_without_examples_omits_example_block():
    spec = PromptSpec(instructions=("Be polite.",), task_template="Input: {text}\nOutput:")
    text = spec.render_text()
    assert "Input: Hi" not in text
    assert "Be polite." in text


def test_to_template_round_trips_through_prompt_template():
    spec = _spec()
    template = spec.to_template()
    assert template.render(text="hey") == spec.render(text="hey")
    assert "text" in template.variables()


def test_with_instructions_and_with_examples_are_immutable_updates():
    spec = _spec()
    new_spec = spec.with_instructions(("Be stern.",))
    assert new_spec.instructions == ("Be stern.",)
    assert spec.instructions == ("Be polite.", "Answer briefly.")

    new_examples = (FewShotExample(input="Bye", output="Goodbye!"),)
    swapped = spec.with_examples(new_examples)
    assert swapped.examples == new_examples
    assert spec.examples != new_examples
