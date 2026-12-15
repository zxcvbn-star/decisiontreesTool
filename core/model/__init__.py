from core.model.chefboostC45.chefboostC45 import ChefboostC45
from core.model.chefboostID3.chefboostID3 import ChefboostID3
from core.model.sklearnDecisionStump.sklearnDecisionStump import SklearnDecisionStump
from core.model.sklearnDecisionTree.sklearnDecisionTree import SklearnDecisionTree
from core.model.sklearnGradientBoosting.sklearnGradientBoosting import SklearnGradientBoosting
from core.model.sklearnRandomForest.sklearnRandomForest import SklearnRandomForest

MODEL_CLASSES = (
    SklearnDecisionTree,
    SklearnDecisionStump,
    SklearnRandomForest,
    SklearnGradientBoosting,
    ChefboostID3,
    ChefboostC45,
)
MODELS = {}
for model_class in MODEL_CLASSES:
    MODELS[model_class.key] = model_class
DEFAULT_MODEL = MODEL_CLASSES[0].key

