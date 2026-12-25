/**
 * Small things live on this layer, which only the player's camera draws: they're skipped in reflections and shadows.
 */
export const DETAIL_LAYER = 1;
/**
 * Only shadow maps draw this layer: it holds the simple shape that casts the player's car's shadow. A shadow camera with a
 * layer above 0 also keeps its own list, which stops it copying the player's.
 */
export const SHADOW_LAYER = 2;
