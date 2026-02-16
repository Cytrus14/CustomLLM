from pathlib import Path
from tokenizers import Tokenizer
from tokenizers.models import BPE
from tokenizers import decoders
from tokenizers.normalizers import NFC
from tokenizers.trainers import BpeTrainer
from tokenizers.pre_tokenizers import ByteLevel
from tokenizers.processors import TemplateProcessing
from src.data_utils import CorpusDataset


fine_web_path = Path("/media/luksdrive2/LLMTrainingData/fineweb/10BT")
fine_web_dataset = CorpusDataset(fine_web_path)

tokenizer = Tokenizer(BPE(unk_token="<|unk|>"))
tokenizer.pre_tokenizer = ByteLevel()
tokenizer.decoder = decoders.ByteLevel()
tokenizer.normalizer = NFC()
tokenizer.post_processor = TemplateProcessing(
    single="<|bos|> $A <|eos|>",
    pair="<|bos|> $A $B <|eos|>",
    special_tokens=[("<|bos|>", 1), ("<|eos|>", 2)],
)

trainer = BpeTrainer(
    vocab_size=8192,
    show_progress=True,
    special_tokens=[
        "<|unk|>",
        "<|bos|>",
        "<|eos|>",
        "<|pad|>",
        "<|user|>",
        "<|assistant|>",
    ],
)

tokenizer.train_from_iterator(
    iterator=fine_web_dataset,
    trainer=trainer,
)
tokenizer.save("tokenizer.json")
