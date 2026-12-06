from pakko.llm.client import LLMInputAttachment


def test_input_attachment_builds_image_content_item() -> None:
    attachment = LLMInputAttachment(
        filename="photo.jpg",
        mime_type="image/jpeg",
        data=b"image-bytes",
    )

    assert attachment.to_content_item() == {
        "type": "input_image",
        "image_url": "data:image/jpeg;base64,aW1hZ2UtYnl0ZXM=",
        "detail": "low",
    }


def test_input_attachment_builds_file_content_item() -> None:
    attachment = LLMInputAttachment(
        filename="report.pdf",
        mime_type="application/pdf",
        data=b"pdf-bytes",
    )

    assert attachment.to_content_item() == {
        "type": "input_file",
        "filename": "report.pdf",
        "file_data": "data:application/pdf;base64,cGRmLWJ5dGVz",
    }
