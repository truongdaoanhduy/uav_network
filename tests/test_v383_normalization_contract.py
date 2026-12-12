import pytest
from uav_network.algorithms.core.models import mlp
from uav_network.algorithms.configuration.schema import LearnerConfig

def test_mlp_rejects_conflicting_normalization_instead_of_ignoring_layer_norm():
    with pytest.raises(ValueError,match='normalization|norm'):
        mlp(3,[4],2,layer_norm=True,batch_norm=True)

@pytest.mark.parametrize('algorithm',['matd3','masac'])
def test_actor_schema_rejects_two_normalizers(algorithm):
    c=LearnerConfig();a=getattr(c,algorithm)
    a.actor_layer_norm=True;a.actor_batch_norm=True
    with pytest.raises(ValueError,match='actor.*normalization|actor.*norm'):
        c.validate()

def test_scalar_output_cannot_be_silently_collapsed_by_normalization():
    with pytest.raises(ValueError,match='scalar|one-dimensional'):
        mlp(3,[4],1,layer_norm=True)
    mlp(3,[4],1,layer_norm=True,norm_last_linear=False)
