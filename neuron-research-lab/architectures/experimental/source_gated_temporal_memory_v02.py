"""SGTM V0.2: fall back to source-gated updates when validity time is absent."""
from architectures.experimental.source_gated_temporal_memory_v01 import SourceGatedTemporalMemoryV01


class SourceGatedTemporalMemoryV02(SourceGatedTemporalMemoryV01):
    version = "SOURCE-GATED-TEMPORAL-MEMORY-V0.2-MISSING-TIME-FALLBACK"

    def step(self, event, step_index):
        if event["kind"] != "query" and event.get("valid_at") is None:
            # Missing time conveys no ordering evidence. Preserve inherited
            # source-corroboration behavior and leave the watermark unchanged.
            return super(SourceGatedTemporalMemoryV01, self).step(event, step_index)
        return super().step(event, step_index)
