import * as THREE from 'three/webgpu';

/** Load an image as a texture, shrunk to fit `limit` to save memory on small devices. */
export async function loadTexture(url: string, limit: number): Promise<THREE.Texture> {
  const map = await new THREE.TextureLoader().loadAsync(url);
  const image = map.image as HTMLImageElement;
  const scale = limit / Math.max(image.width, image.height);
  if (scale >= 1) return map;
  const canvas = document.createElement('canvas');
  canvas.width = Math.round(image.width * scale);
  canvas.height = Math.round(image.height * scale);
  const context = canvas.getContext('2d');
  if (!context) throw new Error('Could not get a 2D canvas to resize textures');
  context.imageSmoothingQuality = 'high';
  context.drawImage(image, 0, 0, canvas.width, canvas.height);
  map.dispose();
  return new THREE.CanvasTexture(canvas);
}
