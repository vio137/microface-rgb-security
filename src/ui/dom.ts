export const esc = (s: unknown): string => String(s ?? '').replace(/[&<>"']/g, (c) => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]!));
export const $ = <T extends HTMLElement>(sel: string, root: ParentNode = document): T | null => root.querySelector<T>(sel);
export const tag = (state: string): string => `<span class="tag ${esc(state)}">${esc(state)}</span>`;
export const kb = (n: number | null | undefined): string => (n === null || n === undefined || n < 0 ? 'n/a' : n === 0 ? 'cached/0' : `${(n / 1024).toFixed(1)} KB`);
