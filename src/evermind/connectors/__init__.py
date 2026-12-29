"""只读本地连接器。输入由宿主明确选择，内容永远当作资料。"""

from .local import Document, Segment, chat_document, discover, git_document, read_document

__all__ = ["Document", "Segment", "chat_document", "discover", "git_document", "read_document"]
