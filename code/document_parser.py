"""
统一文档解析器 — 支持 PDF / Word / TXT 格式（优化十五）

将不同格式的文档统一转换为纯文本，供后续分割和向量化入库。
"""

from pathlib import Path
from io import BytesIO


class DocumentParser:
    """支持 PDF (.pdf)、Word (.docx)、纯文本 (.txt) 的文档解析"""

    # 支持的文件扩展名
    SUPPORTED_EXTENSIONS = {".txt", ".pdf", ".docx", ".doc"}

    @staticmethod
    def parse(file_bytes: bytes, filename: str) -> str:
        """
        根据文件扩展名自动选择解析方法。

        参数:
            file_bytes: 文件的原始字节内容
            filename: 原始文件名（用于判断扩展名）

        返回:
            解析出的纯文本字符串

        异常:
            ValueError: 不支持的文件格式
        """
        ext = Path(filename).suffix.lower()

        if ext not in DocumentParser.SUPPORTED_EXTENSIONS:
            raise ValueError(
                f"不支持的文件格式：{ext}。"
                f"目前支持：{', '.join(DocumentParser.SUPPORTED_EXTENSIONS)}"
            )

        if ext == ".txt":
            return DocumentParser._parse_txt(file_bytes)
        elif ext == ".pdf":
            return DocumentParser._parse_pdf(file_bytes)
        elif ext in (".docx", ".doc"):
            return DocumentParser._parse_docx(file_bytes)
        else:
            raise ValueError(f"不支持的文件格式：{ext}")

    # ---- 内部解析方法 ----

    @staticmethod
    def _parse_txt(file_bytes: bytes) -> str:
        """解析 TXT 文件，自动检测编码（UTF-8 / GBK）"""
        # 去除 UTF-8 BOM（\xef\xbb\xbf）
        if file_bytes[:3] == b'\xef\xbb\xbf':
            return file_bytes[3:].decode("utf-8")

        # 依次尝试常见中文编码
        for encoding in ("utf-8", "gbk", "gb2312", "gb18030"):
            try:
                return file_bytes.decode(encoding)
            except (UnicodeDecodeError, UnicodeError):
                continue

        # 最终兜底：UTF-8 忽略错误字符
        return file_bytes.decode("utf-8", errors="replace")

    @staticmethod
    def _parse_pdf(file_bytes: bytes) -> str:
        """解析 PDF 文件，提取全部页面的文本"""
        try:
            from PyPDF2 import PdfReader
        except ImportError:
            raise ImportError(
                "解析 PDF 需要安装 PyPDF2。请运行：pip install PyPDF2"
            )

        reader = PdfReader(BytesIO(file_bytes))
        text_parts: list[str] = []

        for page in reader.pages:
            page_text = page.extract_text()
            if page_text:
                text_parts.append(page_text)

        if not text_parts:
            raise ValueError("PDF 文件中未提取到文本内容（可能是扫描件或图片型 PDF）")

        return "\n".join(text_parts)

    @staticmethod
    def _parse_docx(file_bytes: bytes) -> str:
        """解析 DOCX 文件，提取全部段落的文本"""
        try:
            from docx import Document as DocxDocument
        except ImportError:
            raise ImportError(
                "解析 DOCX 需要安装 python-docx。请运行：pip install python-docx"
            )

        doc = DocxDocument(BytesIO(file_bytes))
        paragraphs: list[str] = []

        for para in doc.paragraphs:
            if para.text.strip():
                paragraphs.append(para.text)

        if not paragraphs:
            raise ValueError("DOCX 文件中未提取到文本内容")

        return "\n".join(paragraphs)
