import sys
from sklearn.metrics import f1_score, precision_score, recall_score

from Network_Security.Entity.artifact_entity import ClassificationMetricArtifact
from Network_Security.Exception.exception import NetworkSecurityException


def get_classification_score(y_true, y_pred) -> ClassificationMetricArtifact:
    """Compute F1, precision, and recall scores for binary classification."""
    try:
        model_f1_score = float(f1_score(y_true, y_pred))
        model_recall_score = float(recall_score(y_true, y_pred))
        model_precision_score = float(precision_score(y_true, y_pred))

        return ClassificationMetricArtifact(
            f1_score=model_f1_score,
            precision_score=model_precision_score,
            recall_score=model_recall_score,
        )
    except Exception as e:
        raise NetworkSecurityException(e, sys) from e
