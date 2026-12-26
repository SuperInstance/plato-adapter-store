"""Tests for the plato-adapter-store package."""
import pytest

from plato_adapter_store import Adapter, AdapterStore


def test_register_returns_the_first_version():
    store = AdapterStore()

    adapter = store.register("lora-a", "room-1", quality_score=0.8, size_mb=12.5)

    assert isinstance(adapter, Adapter)
    assert adapter.name == "lora-a"
    assert adapter.room == "room-1"
    assert adapter.version == "v1"
    assert adapter.quality_score == pytest.approx(0.8)
    assert adapter.size_mb == pytest.approx(12.5)
    assert adapter.metadata == {}
    assert adapter.created_at > 0


def test_register_increments_the_version_per_room():
    store = AdapterStore()

    first = store.register("lora-a", "room-1", quality_score=0.8, size_mb=12.5)
    second = store.register("lora-a", "room-1", quality_score=0.9, size_mb=13.0)
    other_room = store.register("lora-a", "room-2", quality_score=0.7, size_mb=11.0)

    assert (first.version, second.version) == ("v1", "v2")
    # Version counters are per (name, room).
    assert other_room.version == "v1"


def test_register_copies_the_metadata():
    store = AdapterStore()
    metadata = {"framework": "lorax"}

    adapter = store.register("lora-a", "room-1", quality_score=0.8, size_mb=12.5, metadata=metadata)
    metadata["framework"] = "mutated"

    assert adapter.metadata == {"framework": "lorax"}


def test_register_casts_scores_to_float():
    store = AdapterStore()

    adapter = store.register("lora-a", "room-1", quality_score=1, size_mb=3)

    assert isinstance(adapter.quality_score, float)
    assert isinstance(adapter.size_mb, float)


def test_deploy_returns_the_adapter_and_marks_it_deployed():
    store = AdapterStore()
    adapter = store.register("lora-a", "room-1", quality_score=0.8, size_mb=12.5)

    deployed = store.deploy("lora-a", "room-1", adapter.version)

    assert deployed is adapter
    assert store._deployed[("lora-a", "room-1")] == "v1"


def test_deploy_returns_none_for_an_unknown_version():
    store = AdapterStore()
    store.register("lora-a", "room-1", quality_score=0.8, size_mb=12.5)

    assert store.deploy("lora-a", "room-1", "v99") is None
    assert store.deploy("lora-a", "room-1", "v1") is not None


def test_undeploy_clears_the_deployed_marker():
    store = AdapterStore()
    adapter = store.register("lora-a", "room-1", quality_score=0.8, size_mb=12.5)
    store.deploy("lora-a", "room-1", adapter.version)

    store.undeploy("lora-a", "room-1")

    assert ("lora-a", "room-1") not in store._deployed


def test_undeploy_of_an_unknown_room_is_a_no_op():
    store = AdapterStore()

    store.undeploy("nope", "nope")

    assert store._deployed == {}


def test_latest_returns_the_most_recent_version():
    store = AdapterStore()
    store.register("lora-a", "room-1", quality_score=0.8, size_mb=12.5)
    second = store.register("lora-a", "room-1", quality_score=0.9, size_mb=13.0)

    assert store.latest("lora-a", "room-1") is second


def test_latest_returns_none_when_nothing_is_registered():
    store = AdapterStore()

    assert store.latest("lora-a", "room-1") is None


def test_best_returns_the_highest_quality_across_rooms():
    store = AdapterStore()
    store.register("lora-a", "room-1", quality_score=0.8, size_mb=12.5)
    best = store.register("lora-a", "room-2", quality_score=0.95, size_mb=13.0)
    store.register("lora-a", "room-3", quality_score=0.4, size_mb=9.0)

    assert store.best("lora-a") is best


def test_best_ignores_other_adapter_names():
    store = AdapterStore()
    store.register("lora-a", "room-1", quality_score=0.99, size_mb=12.5)
    other = store.register("lora-b", "room-1", quality_score=0.1, size_mb=1.0)

    assert store.best("lora-b") is other


def test_best_returns_none_for_an_unknown_name():
    store = AdapterStore()

    assert store.best("nope") is None


def test_list_adapters_returns_everything_by_default():
    store = AdapterStore()
    store.register("lora-a", "room-1", quality_score=0.8, size_mb=12.5)
    store.register("lora-a", "room-2", quality_score=0.9, size_mb=13.0)
    store.register("lora-b", "room-1", quality_score=0.5, size_mb=5.0)

    assert len(store.list_adapters()) == 3


def test_list_adapters_filters_by_name_and_room():
    store = AdapterStore()
    store.register("lora-a", "room-1", quality_score=0.8, size_mb=12.5)
    store.register("lora-a", "room-2", quality_score=0.9, size_mb=13.0)
    store.register("lora-b", "room-1", quality_score=0.5, size_mb=5.0)

    assert len(store.list_adapters(name="lora-a")) == 2
    assert len(store.list_adapters(room="room-1")) == 2
    assert len(store.list_adapters(name="lora-a", room="room-1")) == 1


def test_is_improvement_is_true_when_nothing_exists_yet():
    store = AdapterStore()

    assert store.is_improvement(0.1, "room-1", "lora-a") is True


def test_is_improvement_compares_against_the_best_in_that_room():
    store = AdapterStore()
    store.register("lora-a", "room-1", quality_score=0.8, size_mb=12.5)
    store.register("lora-a", "room-1", quality_score=0.6, size_mb=12.5)

    assert store.is_improvement(0.9, "room-1", "lora-a") is True
    assert store.is_improvement(0.8, "room-1", "lora-a") is False
    assert store.is_improvement(0.5, "room-1", "lora-a") is False


def test_is_improvement_ignores_other_rooms():
    store = AdapterStore()
    store.register("lora-a", "room-2", quality_score=0.99, size_mb=12.5)

    assert store.is_improvement(0.1, "room-1", "lora-a") is True


def test_stats_summarise_the_store():
    store = AdapterStore()
    store.register("lora-a", "room-1", quality_score=0.8, size_mb=10.0)
    store.register("lora-a", "room-2", quality_score=0.6, size_mb=20.0)
    store.register("lora-b", "room-1", quality_score=0.4, size_mb=5.0)

    stats = store.stats()

    assert stats["total_adapters"] == 3
    assert stats["by_room"] == {"room-1": 2, "room-2": 1}
    assert stats["by_name"] == {"lora-a": 2, "lora-b": 1}
    assert stats["avg_quality"] == pytest.approx(0.6)
    assert stats["total_size_mb"] == pytest.approx(35.0)


def test_stats_of_an_empty_store():
    stats = AdapterStore().stats()

    assert stats["total_adapters"] == 0
    assert stats["avg_quality"] == 0.0
    assert stats["total_size_mb"] == 0.0
