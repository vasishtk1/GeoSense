export default function Mark({ size = 18 }: { size?: number }) {
  return (
    <svg width={size} height={size} viewBox="0 0 32 32" aria-hidden="true">
      <rect width="32" height="32" rx="4" fill="var(--ink)" />
      <circle cx="16" cy="16" r="8.5" fill="none" stroke="var(--paper)" strokeWidth="2" />
      <path d="M16 4v6M16 22v6M4 16h6M22 16h6" stroke="var(--paper)" strokeWidth="2" />
      <circle cx="16" cy="16" r="2.5" fill="var(--accent)" />
    </svg>
  );
}
