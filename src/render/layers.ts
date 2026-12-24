/**
 * Small things live on this layer, which only the player's camera draws: they're skipped in reflections and shadows.
 */
export const DETAIL_LAYER = 1;
/** Not used by any object. A shadow camera with a layer above 0 keeps its own list, so this stops it copying the player's. */
export const SHADOW_LAYER = 2;
