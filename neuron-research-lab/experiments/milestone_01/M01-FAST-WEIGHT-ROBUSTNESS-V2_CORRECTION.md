# Correction to exact lookup interpretation

The M01 robustness report's limitation sentence said label collisions could make key recovery imperfect. That wording was inaccurate: exact lookup recovers the nearest key and then its stored label; duplicate labels do not impair key recovery. The measured limitation is instead query-key mismatch from added noise, and nearest-key mistakes can return a different label. The raw run is unchanged.
