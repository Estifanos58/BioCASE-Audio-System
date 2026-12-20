"""Task-trained research models exports."""

from biocase_training.models.task_trained.models import build_linear_mean_pool_baseline, build_task_trained_crnn_mil

__all__ = ["build_linear_mean_pool_baseline", "build_task_trained_crnn_mil"]
