"""Star Merry XMas

Pure canvas decoration: a fully decorated christmas tree with blinking lights.
No inputs, no outputs, no widgets - it never enters the prompt and costs no
execution at all. All drawing happens in the frontend companion
(web/js/star_merry_xmas.js).
"""

from comfy_api.latest import io


class StarMerryXmas(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="StarMerryXmas",
            display_name="⭐ Star Merry XMas",
            category="⭐StarNodes/Utilities",
            description="A christmas tree for your canvas. Fully decorated, blinking "
                        "lights, zero inputs and outputs - pure decoration, never "
                        "executes. Happy holidays!",
            inputs=[],
            outputs=[],
        )

    @classmethod
    def execute(cls) -> io.NodeOutput:
        return io.NodeOutput()


NODE_CLASS_MAPPINGS = {
    "StarMerryXmas": StarMerryXmas,
}

NODE_DISPLAY_NAME_MAPPINGS = {
    "StarMerryXmas": "⭐ Star Merry XMas",
}
