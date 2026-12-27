import exifr from 'exifr';
import type { ExifMetadata } from './types';

/** Reads camera data without interpreting it: the time stays as the camera wrote it, in the camera's own clock. */
export async function readExif(file: Blob): Promise<ExifMetadata | null> {
  try {
    const raw = await exifr.parse(file, { tiff: true, exif: true, gps: true, reviveValues: false });
    if (!raw) return null;
    const text = (v: unknown) => (typeof v === 'string' && v.trim() ? v.replace(/\0/g, '').trim() : undefined);
    const meta: ExifMetadata = { make: text(raw.Make), model: text(raw.Model) };
    if (meta.make && meta.model?.toLowerCase().startsWith(meta.make.toLowerCase())) meta.make = undefined;
    const when = /^(\d{4})[:-](\d\d)[:-](\d\d)[ T](\d\d:\d\d(:\d\d)?)/.exec(text(raw.DateTimeOriginal) ?? '');
    if (when && when[1] !== '0000') meta.taken = `${when[1]}-${when[2]}-${when[3]} ${when[4]}`;
    const offset = /^[+-]\d\d:\d\d$/.exec(text(raw.OffsetTimeOriginal) ?? '');
    if (offset) meta.offset = offset[0];
    const f = raw.FocalLengthIn35mmFormat;
    if (typeof f === 'number' && f > 0) {
      meta.focalLength35mm = f;
      meta.hfovDeg = (2 * Math.atan(36 / (2 * f)) * 180) / Math.PI;
    }
    const { latitude: lat, longitude: lng } = raw;
    if (Number.isFinite(lat) && Number.isFinite(lng) && Math.abs(lat) <= 90 && Math.abs(lng) <= 180 && (lat !== 0 || lng !== 0)) meta.gps = { lat, lng };
    return Object.values(meta).some((v) => v !== undefined) ? meta : null;
  } catch {
    return null;
  }
}
