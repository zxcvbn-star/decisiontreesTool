from core.model.sklearnDecisionStump.sklearnDecisionStump import SklearnDecisionStump
from core.model.sklearnDecisionTree.sklearnDecisionTree import SklearnDecisionTree
from core.model.sklearnGradientBoosting.sklearnGradientBoosting import SklearnGradientBoosting
from core.model.sklearnRandomForest.sklearnRandomForest import SklearnRandomForest

MODEL_CLASSES = (
    SklearnDecisionTree,
    SklearnDecisionStump,
    SklearnRandomForest,
    SklearnGradientBoosting,
)
MODELS = {}
for model_class in MODEL_CLASSES:
    MODELS[model_class.key] = model_class
DEFAULT_MODEL = MODEL_CLASSES[0].key

