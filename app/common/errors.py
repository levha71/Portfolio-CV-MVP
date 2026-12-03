"""Единый контракт ошибок (ТЗ раздел 8.2): code, client message, trace_id.
Сырые данные и секреты в ошибках запрещены.
"""

from fastapi import HTTPException


def not_implemented(code: str, message: str) -> HTTPException:
    """Заглушка эндпоинта, реализация которого ещё впереди по плану P0-P7."""
    return HTTPException(
        status_code=501,
        detail={"code": code, "message": message, "trace_id": None},
    )
