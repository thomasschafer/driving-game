import type * as THREE from 'three/webgpu';

/**
 * Have the renderer forget everything it keeps for drawing some objects, which won't be seen again. Without this it would hold
 * on to them for good, even once they're out of the scene and their geometry is gone.
 */
export function release(root: THREE.Object3D): void {
  // The renderer listens for this on every object it draws, though only some kinds are typed as sending it.
  root.traverse((o) => (o as THREE.EventDispatcher<{ dispose: object }> & THREE.Object3D).dispatchEvent({ type: 'dispose' }));
}
