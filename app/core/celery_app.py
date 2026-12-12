from celery import Celery
from kombu.exceptions import EncodeError, OperationalError
from redis.exceptions import ConnectionError as RedisConnectionError
from app.core.config import settings

celery_app = Celery(
    "cs2_coach_tasks",
    broker=settings.CELERY_BROKER_URL,
    backend=settings.CELERY_RESULT_BACKEND,
    include=["app.services.tasks"]
)

celery_app.conf.update(
    task_serializer="json",
    accept_content=["json"],
    result_serializer="json",
    timezone="Asia/Shanghai",
    enable_utc=True,
    task_track_started=True,
    task_time_limit=3600, # 一小时硬性超时
)


def publish_rejected(error):
    # Redis transport wraps a refused connect twice. Do not infer rejection
    # from a generic transport error, disconnect, or a response timeout.
    if isinstance(error, (ConnectionRefusedError, EncodeError)):
        return True
    if isinstance(error, OperationalError):
        error = error.__cause__ or error.__context__
    return isinstance(error, RedisConnectionError) and isinstance(
        error.__cause__ or error.__context__, ConnectionRefusedError
    )
