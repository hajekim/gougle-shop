import React from "react";

const PALETTE = {
  electronics: { bg: "#eef4ff", stroke: "#1b64da", accent: "#93c5fd", tag: "TECH" },
  living: { bg: "#f4f1ea", stroke: "#785a3c", accent: "#d6c5ae", tag: "LIVING" },
  beauty: { bg: "#fdf2f8", stroke: "#be185d", accent: "#f9a8d4", tag: "BEAUTY" },
};

function renderGlyph(catL2, stroke, accent) {
  switch (catL2) {
    case "vacuum":
      return (
        <>
          <line x1="28" y1="62" x2="62" y2="24" stroke={stroke} strokeWidth="4" strokeLinecap="round" />
          <rect x="44" y="28" width="16" height="22" rx="6" fill={accent} stroke={stroke} strokeWidth="2.5" transform="rotate(-38 52 39)" />
          <rect x="18" y="60" width="22" height="7" rx="3.5" fill={stroke} />
        </>
      );
    case "air_care":
      return (
        <>
          <rect x="28" y="18" width="34" height="50" rx="8" fill={accent} stroke={stroke} strokeWidth="2.5" />
          <circle cx="45" cy="36" r="9" fill="#fff" stroke={stroke} strokeWidth="2.5" />
          <line x1="36" y1="54" x2="54" y2="54" stroke={stroke} strokeWidth="2.5" strokeLinecap="round" />
        </>
      );
    case "kitchen_appliance":
      return (
        <>
          <rect x="24" y="24" width="38" height="42" rx="9" fill={accent} stroke={stroke} strokeWidth="2.5" />
          <path d="M62 32 C72 32 72 52 62 52" fill="none" stroke={stroke} strokeWidth="3" />
          <rect x="32" y="34" width="22" height="10" rx="4" fill="#fff" stroke={stroke} strokeWidth="2" />
        </>
      );
    case "audio":
      return (
        <>
          <rect x="24" y="24" width="42" height="38" rx="14" fill={accent} stroke={stroke} strokeWidth="2.5" />
          <circle cx="38" cy="43" r="6" fill="#fff" stroke={stroke} strokeWidth="2.5" />
          <circle cx="52" cy="43" r="6" fill="#fff" stroke={stroke} strokeWidth="2.5" />
        </>
      );
    case "charging":
    case "desk":
      return (
        <>
          <rect x="22" y="26" width="46" height="34" rx="7" fill={accent} stroke={stroke} strokeWidth="2.5" />
          <line x1="34" y1="40" x2="56" y2="40" stroke={stroke} strokeWidth="3" strokeLinecap="round" />
          <circle cx="36" cy="50" r="3" fill={stroke} />
          <circle cx="45" cy="50" r="3" fill={stroke} />
          <circle cx="54" cy="50" r="3" fill={stroke} />
        </>
      );
    case "lighting":
      return (
        <>
          <path d="M30 42 L45 20 L60 42 Z" fill={accent} stroke={stroke} strokeWidth="2.5" strokeLinejoin="round" />
          <line x1="45" y1="42" x2="45" y2="62" stroke={stroke} strokeWidth="3" />
          <line x1="33" y1="62" x2="57" y2="62" stroke={stroke} strokeWidth="3.5" strokeLinecap="round" />
        </>
      );
    case "fragrance":
      return (
        <>
          <rect x="31" y="34" width="28" height="32" rx="6" fill={accent} stroke={stroke} strokeWidth="2.5" />
          <rect x="39" y="26" width="12" height="8" rx="2" fill="#fff" stroke={stroke} strokeWidth="2" />
          <line x1="42" y1="26" x2="35" y2="14" stroke={stroke} strokeWidth="2" strokeLinecap="round" />
          <line x1="48" y1="26" x2="56" y2="14" stroke={stroke} strokeWidth="2" strokeLinecap="round" />
        </>
      );
    case "tableware":
    case "kitchen":
      return (
        <>
          <ellipse cx="45" cy="52" rx="24" ry="12" fill={accent} stroke={stroke} strokeWidth="2.5" />
          <ellipse cx="45" cy="49" rx="15" ry="6" fill="#fff" stroke={stroke} strokeWidth="2" />
        </>
      );
    case "bedding":
    case "towel":
    case "rug":
      return (
        <>
          <rect x="20" y="30" width="50" height="14" rx="5" fill={accent} stroke={stroke} strokeWidth="2.5" />
          <rect x="20" y="46" width="50" height="14" rx="5" fill="#fff" stroke={stroke} strokeWidth="2.5" />
        </>
      );
    case "skincare":
    case "suncare":
    case "body_care":
    case "hair_care":
    case "lip_care":
    case "makeup":
      return (
        <>
          <rect x="32" y="28" width="26" height="38" rx="7" fill={accent} stroke={stroke} strokeWidth="2.5" />
          <rect x="37" y="18" width="16" height="10" rx="3" fill="#fff" stroke={stroke} strokeWidth="2.5" />
          <rect x="37" y="40" width="16" height="12" rx="3" fill="#fff" />
        </>
      );
    default:
      return (
        <>
          <rect x="24" y="24" width="42" height="40" rx="8" fill={accent} stroke={stroke} strokeWidth="2.5" />
          <line x1="24" y1="38" x2="66" y2="38" stroke={stroke} strokeWidth="2.5" />
        </>
      );
  }
}

export default function ProductThumb({ categoryL1, categoryL2, isRecalled, giftWrap }) {
  const pal = PALETTE[categoryL1] || PALETTE.living;
  return (
    <div
      style={{
        position: "relative",
        borderRadius: 10,
        background: pal.bg,
        height: 92,
        display: "flex",
        alignItems: "center",
        justifyContent: "center",
        marginBottom: 8,
        overflow: "hidden",
      }}
    >
      <svg width="90" height="80" viewBox="0 0 90 80" role="img" aria-hidden="true">
        {renderGlyph(categoryL2, pal.stroke, pal.accent)}
      </svg>
      <span
        style={{
          position: "absolute",
          top: 7,
          left: 8,
          fontSize: 10,
          fontWeight: 700,
          letterSpacing: "0.04em",
          color: pal.stroke,
          background: "rgba(255,255,255,0.85)",
          padding: "2px 6px",
          borderRadius: 6,
        }}
      >
        {pal.tag}
      </span>
      {giftWrap && !isRecalled && (
        <span
          style={{
            position: "absolute",
            top: 7,
            right: 8,
            fontSize: 10,
            fontWeight: 600,
            color: "#0d8a5f",
            background: "#ecfdf5",
            padding: "2px 6px",
            borderRadius: 6,
          }}
        >
          선물포장
        </span>
      )}
      {isRecalled && (
        <span
          style={{
            position: "absolute",
            top: 7,
            right: 8,
            fontSize: 10,
            fontWeight: 700,
            color: "#b45309",
            background: "#fffbeb",
            padding: "2px 6px",
            borderRadius: 6,
          }}
        >
          리콜안내
        </span>
      )}
    </div>
  );
}
