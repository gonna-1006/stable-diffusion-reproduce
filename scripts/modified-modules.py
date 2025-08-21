from transformers import CLIPTokenizer, CLIPTextModel

class CLIPTextModel(AbstractEncoder):
    # 修改model_name_or_path为本地路径
    def __init__(self, model_name_or_path: str = "/root/autodl-tmp/models/clip/openai/clip-vit-large-patch14/", device="cpu"):
        super().__init__()
        self.tokenizer = CLIPTokenizer.from_pretrained(model_name_or_path, local_files_only=True)
        self.transformer = CLIPTextModel.from_pretrained(model_name_or_path, local_files_only=True)
        self.device = device