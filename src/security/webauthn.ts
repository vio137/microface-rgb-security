/**
 * Optional passkey demo. A real deployment must create the challenge on a server and verify the assertion
 * there. Here the challenge is generated locally, so this only proves the authenticator works, not that a
 * server trusts it. It is independent of the face check on purpose.
 */
const LS = 'microface.credential';
const rand = (n: number) => crypto.getRandomValues(new Uint8Array(n));
const b64 = (b: ArrayBuffer) => btoa(String.fromCharCode(...new Uint8Array(b)));
const unb64 = (s: string) => Uint8Array.from(atob(s), (c) => c.charCodeAt(0));

export const webauthnSupported = (): boolean => typeof PublicKeyCredential !== 'undefined' && !!navigator.credentials;
export const hasPasskey = (): boolean => !!localStorage.getItem(LS);

export async function registerPasskey(): Promise<string> {
  const cred = (await navigator.credentials.create({
    publicKey: {
      challenge: rand(32),
      rp: { name: 'MicroFace demo', id: location.hostname },
      user: { id: rand(16), name: 'demo-user', displayName: 'MicroFace demo user' },
      pubKeyCredParams: [{ type: 'public-key', alg: -7 }, { type: 'public-key', alg: -257 }],
      authenticatorSelection: { userVerification: 'preferred', residentKey: 'preferred' },
      timeout: 60000
    }
  })) as PublicKeyCredential | null;
  if (!cred) throw new Error('cancelled');
  localStorage.setItem(LS, b64(cred.rawId));
  return 'Passkey created on this device.';
}

export async function assertPasskey(): Promise<string> {
  const id = localStorage.getItem(LS);
  if (!id) throw new Error('no passkey registered');
  const a = await navigator.credentials.get({
    publicKey: { challenge: rand(32), allowCredentials: [{ type: 'public-key', id: unb64(id) }], userVerification: 'preferred', timeout: 60000 }
  });
  if (!a) throw new Error('cancelled');
  return 'Authenticator responded. (Local demo: a server must verify the signature in production.)';
}

export const removePasskey = (): void => localStorage.removeItem(LS);
