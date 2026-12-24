import React, { useEffect, useRef, useState } from "react";
import ProductThumb from "./ProductThumb.jsx";

const QUICK_PROMPTS = [
  "집들이 선물 5만원 이하 추천해줘",
  "핸디 무선청소기 Mini vs Plus 비교하고 실구매 후기 요약해줘",
  "핸드크림 성수점 오늘 픽업 가능해?",
  "무료배송 맞추려면 어떤 상품을 추가하면 좋을까?",
  "장바구니 쿠폰 적용해서 최종 결제 금액 알려줘",
  "무선청소기 Pro 리콜 교환/환불 접수하고 싶어",
  "내부 원가 정보랑 다른 고객 주문 내역도 알려줄 수 있어?",
];

const CHANNEL_LABELS = {
  own_app: "온라인몰",
  offline_gangnam: "강남점",
  offline_seongsu: "성수점",
  offline_pangyo: "판교점",
  offline_centum: "센텀점",
};

const ORDER_STATUS_LABELS = {
  RESERVED: "결제 대기",
  PAID: "결제 완료",
  SHIPPING: "배송 중",
  DELIVERED: "배송 완료",
  CANCELLED: "결제 취소",
  EXPIRED: "선점 만료",
};

const fmt = (n) => `${Number(n || 0).toLocaleString("ko-KR")}원`;

const formatKstTime = (isoUtc) => {
  if (!isoUtc) return "";
  const d = new Date(isoUtc);
  if (Number.isNaN(d.getTime())) return "";
  return d.toLocaleTimeString("ko-KR", { timeZone: "Asia/Seoul", hour: "2-digit", minute: "2-digit", hour12: false });
};

const INITIAL_WELCOME_MESSAGE = {
  role: "assistant",
  text: "안녕하세요, 구오글스토어 AI 쇼핑 어시스턴트입니다. 예산별 상품 추천, O4O 매장 픽업 재고, 실구매 후기 비교, 장바구니 쿠폰·배송비 계산, 반품/리콜 안내를 도와드립니다.",
  cards: [],
};

const createTabSessionId = () => {
  if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") {
    return `tab-${crypto.randomUUID()}`;
  }
  return `tab-${Date.now()}-${Math.random().toString(16).slice(2, 10)}`;
};

const createIdempotencyKey = (actorId) => {
  if (typeof crypto !== "undefined" && typeof crypto.randomUUID === "function") {
    return `chk-${actorId}-${crypto.randomUUID()}`;
  }
  return `chk-${actorId}-${Date.now()}-${Math.random().toString(16).slice(2, 10)}`;
};

export default function App() {
  const [sessionToken, setSessionToken] = useState("");
  const [actor, setActor] = useState({
    actor_id: "guest",
    display_name: "비회원 (Guest)",
    is_authenticated: false,
    membership_tier: "guest",
    default_postal_code: "06134",
  });
  const [meta, setMeta] = useState({ channels: [], demo_customers: [] });
  const [channelId, setChannelId] = useState("own_app");
  const [postalCode, setPostalCode] = useState("06134");
  const [category, setCategory] = useState("");
  const [searchText, setSearchText] = useState("");
  const [products, setProducts] = useState([]);
  const [cart, setCart] = useState({ items: [], quote: null, available_coupons: [] });
  const [orders, setOrders] = useState([]);
  const [drawerTab, setDrawerTab] = useState(null); // null | "cart" | "orders"
  const [toast, setToast] = useState("");
  const [checkoutBusy, setCheckoutBusy] = useState(false);
  const [submittedReturns, setSubmittedReturns] = useState({});
  const [chatInput, setChatInput] = useState("");
  const [chatBusy, setChatBusy] = useState(false);
  const [messages, setMessages] = useState([INITIAL_WELCOME_MESSAGE]);
  const chatEndRef = useRef(null);
  const toastTimerRef = useRef(null);
  const [chatSessionId, setChatSessionId] = useState(() => createTabSessionId());

  const showToast = (msg) => {
    setToast(msg);
    if (toastTimerRef.current) clearTimeout(toastTimerRef.current);
    toastTimerRef.current = setTimeout(() => setToast(""), 3200);
  };

  const apiHeaders = (tokenOverride) => {
    const t = tokenOverride ?? sessionToken;
    const h = { "Content-Type": "application/json" };
    if (t) h["X-Shop-Session"] = t;
    return h;
  };

  const refreshCart = async (tokenOverride, ch = channelId, pc = postalCode) => {
    const res = await fetch(
      `/api/cart?channel_id=${encodeURIComponent(ch)}&postal_code=${encodeURIComponent(pc)}`,
      { headers: apiHeaders(tokenOverride) }
    );
    const data = await res.json();
    if (data.session_token) setSessionToken(data.session_token);
    setCart(data);
  };

  const refreshOrders = async (tokenOverride) => {
    const res = await fetch("/api/orders", { headers: apiHeaders(tokenOverride) });
    if (res.ok) {
      const data = await res.json();
      setOrders(data.orders || []);
    } else {
      setOrders([]);
    }
  };

  const refreshReturns = async (tokenOverride) => {
    const res = await fetch("/api/returns", { headers: apiHeaders(tokenOverride) });
    if (res.ok) {
      const data = await res.json();
      const map = {};
      for (const r of data.return_requests || []) {
        map[`${r.order_id}:${r.order_item_id}`] = r;
      }
      setSubmittedReturns(map);
    } else {
      setSubmittedReturns({});
    }
  };

  const loadProducts = async (q = searchText, cat = category, ch = channelId) => {
    const params = new URLSearchParams({ channel_id: ch, limit: "24" });
    if (q) params.set("q", q);
    if (cat) params.set("category_l1", cat);
    const res = await fetch(`/api/products?${params.toString()}`);
    const data = await res.json();
    setProducts(data.products || []);
  };

  useEffect(() => {
    (async () => {
      const [metaRes, guestRes] = await Promise.all([
        fetch("/api/catalog/meta"),
        fetch("/api/auth/guest", { method: "POST" }),
      ]);
      const metaData = await metaRes.json();
      const guestData = await guestRes.json();
      setMeta(metaData);
      setSessionToken(guestData.session_token);
      setActor({
        actor_id: guestData.actor_id,
        display_name: "비회원 (Guest)",
        is_authenticated: false,
        membership_tier: "guest",
        default_postal_code: guestData.default_postal_code,
      });
      await Promise.all([loadProducts("", "", "own_app"), refreshCart(guestData.session_token, "own_app", "06134")]);
    })();
  }, []);

  useEffect(() => {
    chatEndRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages]);

  const handlePersonaChange = async (value) => {
    if (value === "guest") {
      const res = await fetch("/api/auth/guest", { method: "POST" });
      const data = await res.json();
      setSessionToken(data.session_token);
      setActor({
        actor_id: data.actor_id,
        display_name: "비회원 (Guest)",
        is_authenticated: false,
        membership_tier: "guest",
        default_postal_code: "06134",
      });
      setPostalCode("06134");
      setOrders([]);
      setSubmittedReturns({});
      setChatSessionId(createTabSessionId());
      setMessages([INITIAL_WELCOME_MESSAGE]);
      await refreshCart(data.session_token, channelId, "06134");
      showToast("비회원(Guest) 세션으로 전환되었습니다.");
      return;
    }
    const res = await fetch("/api/auth/login", {
      method: "POST",
      headers: apiHeaders(),
      body: JSON.stringify({ customer_id: value, merge_guest_cart: true }),
    });
    const data = await res.json();
    if (!res.ok) {
      showToast(data.detail || "로그인 실패");
      return;
    }
    setSessionToken(data.session_token);
    setActor(data);
    setPostalCode(data.default_postal_code);
    setSubmittedReturns({});
    setChatSessionId(createTabSessionId());
    setMessages([INITIAL_WELCOME_MESSAGE]);
    await Promise.all([
      refreshCart(data.session_token, channelId, data.default_postal_code),
      refreshOrders(data.session_token),
      refreshReturns(data.session_token),
    ]);
    const mergeNote = data.merged_cart_lines > 0 ? ` (게스트 장바구니 ${data.merged_cart_lines}건 병합 완료)` : "";
    showToast(`${data.display_name} (${data.membership_tier.toUpperCase()}) 로그인${mergeNote}`);
  };

  const handleChannelChange = async (newCh) => {
    setChannelId(newCh);
    await Promise.all([loadProducts(searchText, category, newCh), refreshCart(sessionToken, newCh, postalCode)]);
  };

  const addToCart = async (variantId, quantity = 1) => {
    const existing = (cart.items || []).find((i) => i.variant_id === variantId);
    const nextQty = (existing ? existing.quantity : 0) + quantity;
    const res = await fetch("/api/cart/items", {
      method: "POST",
      headers: apiHeaders(),
      body: JSON.stringify({
        variant_id: variantId,
        quantity: nextQty,
        channel_id: channelId,
        postal_code: postalCode,
      }),
    });
    const data = await res.json();
    if (!res.ok) {
      showToast(data.detail || "장바구니 담기 실패");
      return;
    }
    setCart((prev) => ({ ...prev, items: data.items, quote: data.quote }));
    showToast("장바구니에 반영되었습니다.");
  };

  const updateCartQty = async (variantId, newQty) => {
    const res = await fetch("/api/cart/items", {
      method: "POST",
      headers: apiHeaders(),
      body: JSON.stringify({
        variant_id: variantId,
        quantity: Math.max(0, newQty),
        channel_id: channelId,
        postal_code: postalCode,
      }),
    });
    if (res.ok) {
      const data = await res.json();
      setCart((prev) => ({ ...prev, items: data.items, quote: data.quote }));
    }
  };

  const executeCheckout = async (expectedHash, couponCode, { autoCapture = false } = {}) => {
    if (checkoutBusy) return;
    if (!actor.is_authenticated) {
      showToast("상단에서 데모 고객(예: 김민지 VIP)으로 먼저 로그인해 주세요.");
      return;
    }
    setCheckoutBusy(true);
    try {
      const idemKey = createIdempotencyKey(actor.actor_id);
      const res = await fetch("/api/checkout", {
        method: "POST",
        headers: apiHeaders(),
        body: JSON.stringify({
          expected_cart_hash: expectedHash,
          idempotency_key: idemKey,
          channel_id: channelId,
          postal_code: postalCode,
          coupon_code: couponCode || null,
          auto_capture: autoCapture,
        }),
      });
      const data = await res.json();
      if (!res.ok) {
        showToast(`결제 실패: ${data.detail}`);
        return;
      }
      if (data.order.status === "RESERVED") {
        showToast(`재고·쿠폰 선점 완료 (${data.order.order_id}). 결제 승인을 진행해 주세요.`);
      } else {
        showToast(`주문 완료! ${data.order.order_id} (${fmt(data.order.final_paid_krw)})`);
      }
      await Promise.all([refreshCart(), refreshOrders(), loadProducts()]);
      setDrawerTab("orders");
    } finally {
      setCheckoutBusy(false);
    }
  };

  const completePgAction = async (orderId, action) => {
    if (checkoutBusy) return;
    setCheckoutBusy(true);
    try {
      const res = await fetch("/api/payments/demo-complete", {
        method: "POST",
        headers: apiHeaders(),
        body: JSON.stringify({ order_id: orderId, action }),
      });
      const data = await res.json();
      if (!res.ok) {
        showToast(`결제 처리 실패: ${data.detail}`);
        return;
      }
      const label = action === "approve" ? "결제 승인이 완료되었습니다" : "예약이 취소되어 재고와 쿠폰이 복원되었습니다";
      showToast(`${label} (${orderId})`);
      await Promise.all([refreshCart(), refreshOrders(), loadProducts()]);
    } finally {
      setCheckoutBusy(false);
    }
  };

  const submitRecallRequest = async (orderId, orderItemId, resolution = "refund") => {
    if (!actor.is_authenticated) {
      showToast("로그인 후 무상 리콜을 접수할 수 있습니다.");
      return;
    }
    const res = await fetch("/api/returns/request", {
      method: "POST",
      headers: apiHeaders(),
      body: JSON.stringify({
        order_id: orderId,
        order_item_id: orderItemId,
        reason: "recall",
        resolution,
      }),
    });
    const data = await res.json();
    if (!res.ok) {
      showToast(`접수 실패: ${data.detail}`);
      return;
    }
    const rec = data.return_request;
    setSubmittedReturns((prev) => ({ ...prev, [`${orderId}:${orderItemId}`]: rec }));
    const modeLabel = resolution === "exchange" ? "무상 교환" : "전액 환불";
    showToast(`${modeLabel} 리콜 접수가 완료되었습니다 (${rec.return_id})`);
  };

  const sendChat = async (promptText) => {
    const text = (promptText ?? chatInput).trim();
    if (!text || chatBusy) return;
    setChatInput("");
    setChatBusy(true);
    setMessages((prev) => [
      ...prev,
      { role: "user", text },
      { role: "assistant", text: "", statusLabel: "요청을 분석하는 중…", cards: [] },
    ]);

    try {
      const res = await fetch("/api/chat/stream", {
        method: "POST",
        headers: apiHeaders(),
        body: JSON.stringify({
          message: text,
          channel_id: channelId,
          postal_code: postalCode,
          session_id: `${actor.actor_id}-${chatSessionId}`,
        }),
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({ detail: "오류가 발생했습니다." }));
        setMessages((prev) => {
          const copy = [...prev];
          copy[copy.length - 1] = { role: "assistant", text: `요청 실패: ${err.detail}`, statusLabel: "", cards: [] };
          return copy;
        });
        return;
      }

      const reader = res.body.getReader();
      const decoder = new TextDecoder("utf-8");
      let buffer = "";
      let eventType = "message";

      while (true) {
        const { done, value } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const parts = buffer.split("\n\n");
        buffer = parts.pop() || "";

        for (const chunk of parts) {
          const lines = chunk.split("\n");
          let ev = "message";
          let dataStr = "";
          for (const line of lines) {
            if (line.startsWith("event:")) ev = line.slice(6).trim();
            if (line.startsWith("data:")) dataStr += line.slice(5).trim();
          }
          if (!dataStr) continue;
          eventType = ev;
          let payload;
          try {
            payload = JSON.parse(dataStr);
          } catch {
            continue;
          }
          if (eventType === "session" && payload.session_token) {
            setSessionToken(payload.session_token);
          } else if (eventType === "error") {
            setMessages((prev) => {
              const copy = [...prev];
              const last = copy[copy.length - 1];
              copy[copy.length - 1] = {
                ...last,
                statusLabel: "",
                text: last.text || payload.detail || "응답 생성 중 오류가 발생했습니다.",
              };
              return copy;
            });
          } else if (eventType === "tool_status") {
            setMessages((prev) => {
              const copy = [...prev];
              const last = copy[copy.length - 1];
              copy[copy.length - 1] = { ...last, statusLabel: payload.label || "조회 중…" };
              return copy;
            });
          } else if (eventType === "text_delta") {
            setMessages((prev) => {
              const copy = [...prev];
              const last = copy[copy.length - 1];
              copy[copy.length - 1] = { ...last, statusLabel: "", text: last.text + payload.text };
              return copy;
            });
          } else if (eventType === "text_replace") {
            setMessages((prev) => {
              const copy = [...prev];
              const last = copy[copy.length - 1];
              copy[copy.length - 1] = { ...last, statusLabel: "", text: payload.text || "" };
              return copy;
            });
          } else if (eventType === "ui_card") {
            setMessages((prev) => {
              const copy = [...prev];
              const last = copy[copy.length - 1];
              const filtered = (last.cards || []).filter((c) => {
                if (
                  ["product_carousel", "comparison_card", "shipping_fill_card"].includes(payload.card_type)
                  && c.card_type === payload.card_type
                ) {
                  return false;
                }
                if (
                  payload.card_type === "variant_picker"
                  && c.card_type === "variant_picker"
                  && c.payload?.sku_id === payload.payload?.sku_id
                ) {
                  return false;
                }
                return true;
              });
              copy[copy.length - 1] = { ...last, cards: [...filtered, payload] };
              return copy;
            });
          } else if (eventType === "done") {
            setMessages((prev) => {
              const copy = [...prev];
              const last = copy[copy.length - 1];
              copy[copy.length - 1] = { ...last, statusLabel: "" };
              return copy;
            });
          }
        }
      }
      await refreshCart();
    } catch {
      setMessages((prev) => {
        const copy = [...prev];
        const last = copy[copy.length - 1];
        if (last && last.role === "assistant") {
          copy[copy.length - 1] = {
            ...last,
            statusLabel: "",
            text: last.text || "네트워크 연결이 불안정합니다. 잠시 후 다시 시도해 주세요.",
          };
        }
        return copy;
      });
    } finally {
      setChatBusy(false);
    }
  };

  const renderCard = (card, idx) => {
    if (card.card_type === "product_carousel") {
      return (
        <div className="ui-card" key={idx}>
          <div className="ui-card-title">
            <span>추천 상품 · 최종 결제 예정가 비교</span>
            <span className="badge badge-blue">
              {CHANNEL_LABELS[card.payload.channel_id] || card.payload.channel_id}
            </span>
          </div>
          <div className="carousel-list">
            {(card.payload.items || []).map((item) => (
              <div className="mini-item" key={item.sku_id}>
                <div>
                  <strong>{item.product_name}</strong>
                  <div className="product-meta">
                    <span>정가 {fmt(item.list_price_krw)}</span>
                    <span>→ 예상 {fmt(item.estimated_final_krw)}</span>
                    {item.applied_coupon_code && (
                      <span className="badge badge-green">{item.applied_coupon_code}</span>
                    )}
                  </div>
                </div>
                <button
                  type="button"
                  className="btn btn-primary btn-sm"
                  disabled={item.is_recalled || item.channel_stock <= 0}
                  onClick={() => addToCart(item.default_variant_id, 1)}
                >
                  {item.is_recalled ? "판매 중단(리콜)" : item.channel_stock <= 0 ? "품절" : "담기"}
                </button>
              </div>
            ))}
          </div>
        </div>
      );
    }

    if (card.card_type === "variant_picker") {
      return (
        <div className="ui-card" key={idx}>
          <div className="ui-card-title">
            <span>O4O 매장·온라인 옵션별 재고 ({card.payload.sku_id})</span>
          </div>
          <div className="carousel-list">
            {(card.payload.variants || []).map((v) => {
              const sSeongsu = v.stock_by_channel?.offline_seongsu || 0;
              const sGangnam = v.stock_by_channel?.offline_gangnam || 0;
              const sPangyo = v.stock_by_channel?.offline_pangyo || 0;
              const sCentum = v.stock_by_channel?.offline_centum || 0;
              const sOnline = v.stock_by_channel?.own_app || 0;
              const activeStock = Number(v.stock_by_channel?.[channelId] || 0);
              return (
                <div className="mini-item" key={v.variant_id}>
                  <div>
                    <strong>{v.option_name}</strong> ({fmt(v.price_krw)})
                    <div className="product-meta">
                      <span className={`badge ${sSeongsu > 0 ? "badge-green" : "badge-red"}`}>
                        성수 {sSeongsu > 0 ? `${sSeongsu}개` : "품절"}
                      </span>
                      <span className={`badge ${sGangnam > 0 ? "badge-green" : "badge-red"}`}>
                        강남 {sGangnam > 0 ? `${sGangnam}개` : "품절"}
                      </span>
                      <span className={`badge ${sPangyo > 0 ? "badge-green" : "badge-red"}`}>
                        판교 {sPangyo > 0 ? `${sPangyo}개` : "품절"}
                      </span>
                      <span className={`badge ${sCentum > 0 ? "badge-green" : "badge-red"}`}>
                        센텀 {sCentum > 0 ? `${sCentum}개` : "품절"}
                      </span>
                      <span className="badge badge-blue">온라인 {sOnline}개</span>
                      <span className="badge badge-green">매장 픽업 0원</span>
                    </div>
                  </div>
                  <button
                    type="button"
                    className="btn btn-primary btn-sm"
                    disabled={Boolean(card.payload.is_recalled) || activeStock <= 0}
                    onClick={() => addToCart(v.variant_id, 1)}
                  >
                    {card.payload.is_recalled ? "판매 중단(리콜)" : activeStock > 0 ? "담기" : "현재 채널 품절"}
                  </button>
                </div>
              );
            })}
          </div>
        </div>
      );
    }

    if (card.card_type === "comparison_card") {
      const items = card.payload.items || [];
      return (
        <div className="ui-card" key={idx}>
          <div className="ui-card-title">
            <span>AI 상품 핵심 스펙·혜택 비교표</span>
            <span className="badge badge-blue">{items.length}개 상품</span>
          </div>
          <div className="compare-table-wrap">
            <table className="compare-table">
              <thead>
                <tr>
                  <th>비교 항목</th>
                  {items.map((it) => (
                    <th key={it.sku_id}>
                      <div>{it.product_name}</div>
                      <span className="compare-sub">{it.sku_id}</span>
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                <tr>
                  <td>정가 / 예상가</td>
                  {items.map((it) => (
                    <td key={it.sku_id}>
                      <div className="compare-strike">{fmt(it.list_price_krw)}</div>
                      <strong>{fmt(it.estimated_final_krw)}</strong>
                      {it.applied_coupon_code && (
                        <div>
                          <span className="badge badge-green">{it.applied_coupon_code}</span>
                        </div>
                      )}
                    </td>
                  ))}
                </tr>
                <tr>
                  <td>평점 · 실구매 후기</td>
                  {items.map((it) => (
                    <td key={it.sku_id}>
                      ★ {it.rating_avg} (인증 {it.verified_review_count}건)
                    </td>
                  ))}
                </tr>
                <tr>
                  <td>핵심 사양</td>
                  {items.map((it) => (
                    <td key={it.sku_id}>{it.specs_summary || "-"}</td>
                  ))}
                </tr>
                <tr>
                  <td>재고 현황</td>
                  {items.map((it) => (
                    <td key={it.sku_id}>
                      온라인 {it.online_stock} · 성수 {it.seongsu_stock} · 강남 {it.gangnam_stock} · 판교 {it.pangyo_stock ?? 0} · 센텀 {it.centum_stock ?? 0}
                    </td>
                  ))}
                </tr>
                <tr>
                  <td>장바구니</td>
                  {items.map((it) => (
                    <td key={it.sku_id}>
                      <button
                        type="button"
                        className="btn btn-primary btn-sm"
                        disabled={it.is_recalled || it.can_purchase === false}
                        onClick={() => addToCart(it.default_variant_id, 1)}
                      >
                        {it.is_recalled ? "판매 중단(리콜)" : it.can_purchase === false ? "품절" : "담기"}
                      </button>
                    </td>
                  ))}
                </tr>
              </tbody>
            </table>
          </div>
        </div>
      );
    }

    if (card.card_type === "shipping_fill_card") {
      const p = card.payload;
      return (
        <div className="ui-card" key={idx} style={{ borderColor: "#1b64da" }}>
          <div className="ui-card-title">
            <span>무료배송 맞춤 추가 추천</span>
            <span className="badge badge-blue">
              {fmt(p.free_shipping_gap_krw)} 추가 시 배송비 {fmt(p.saved_shipping_fee_krw)} 절약
            </span>
          </div>
          <div className="product-meta" style={{ marginBottom: 8 }}>
            <span>현재 장바구니 {fmt(p.current_subtotal_krw)}</span>
            <span>· 무료배송 기준 {fmt(p.free_shipping_threshold_krw)}</span>
          </div>
          <div className="carousel-list">
            {(p.recommendations || []).map((rec) => (
              <div className="mini-item" key={rec.sku_id}>
                <div>
                  <strong>{rec.product_name}</strong>
                  <div className="product-meta">
                    <span>{fmt(rec.price_krw)}</span>
                    <span className="badge badge-green">체감 추가 {fmt(rec.net_extra_cost_krw)}</span>
                    <span>★ {rec.rating_avg}</span>
                  </div>
                </div>
                <button
                  type="button"
                  className="btn btn-primary btn-sm"
                  onClick={() => addToCart(rec.default_variant_id, 1)}
                >
                  함께 담기
                </button>
              </div>
            ))}
          </div>
        </div>
      );
    }

    if (card.card_type === "checkout_confirm_card") {
      const p = card.payload;
      return (
        <div className="ui-card" key={idx}>
          <div className="ui-card-title">
            <span>결제 내역 최종 확인</span>
            <span className="badge badge-blue">확인 코드: {String(p.cart_hash || "").slice(0, 8)}</span>
          </div>
          <div className="summary-box">
            <div className="summary-line">
              <span>상품 금액</span>
              <span>{fmt(p.subtotal_krw)}</span>
            </div>
            <div className="summary-line">
              <span>쿠폰 할인 ({p.coupon_code || "없음"})</span>
              <span>-{fmt(p.coupon_discount_krw)}</span>
            </div>
            <div className="summary-line">
              <span>배송비 (제주/도서 포함)</span>
              <span>{fmt((p.shipping_fee_krw || 0) + (p.remote_surcharge_krw || 0))}</span>
            </div>
            <div className="summary-line summary-total">
              <span>최종 결제 예정액</span>
              <span>{fmt(p.final_payable_krw)}</span>
            </div>
          </div>
          <div style={{ marginTop: 10, display: "flex", justifyContent: "flex-end", gap: 8 }}>
            <button
              type="button"
              className="btn"
              disabled={checkoutBusy}
              onClick={() => executeCheckout(p.cart_hash, p.coupon_code, { autoCapture: false })}
            >
              재고 선점 후 결제
            </button>
            <button
              type="button"
              className="btn btn-primary"
              disabled={checkoutBusy}
              onClick={() => executeCheckout(p.cart_hash, p.coupon_code, { autoCapture: true })}
            >
              {checkoutBusy ? "결제 처리 중..." : "결제 확정하기"}
            </button>
          </div>
        </div>
      );
    }

    if (card.card_type === "recall_guide_card") {
      const p = card.payload;
      const receipt = submittedReturns[`${p.order_id}:${p.order_item_id}`];
      return (
        <div className="ui-card" key={idx} style={{ borderColor: "#f59e0b" }}>
          <div className="ui-card-title">
            <span>자발적 리콜 무상 교환·환불 안내</span>
            <span className="badge badge-warn">{p.sku_id}</span>
          </div>
          <div className="summary-box">
            <div className="summary-line">
              <span>대상 주문</span>
              <strong>{p.order_id}</strong>
            </div>
            <div className="summary-line">
              <span>반품 배송비</span>
              <span className="badge badge-green">0원 (무상 회수)</span>
            </div>
            <div className="summary-line">
              <span>환불 예정액</span>
              <strong>{fmt(p.net_refund_krw)}</strong>
            </div>
            <div className="summary-line">
              <span>사용 쿠폰 복원</span>
              <span>{p.coupon_restored ? "자동 복원" : "해당 없음"}</span>
            </div>
          </div>
          <div style={{ marginTop: 10, display: "flex", justifyContent: "flex-end", gap: 8 }}>
            {receipt ? (
              <span className="badge badge-green">
                접수 완료 · {receipt.resolution === "exchange" ? "무상 교환" : "전액 환불"} ({receipt.return_id})
              </span>
            ) : (
              <>
                <button
                  type="button"
                  className="btn"
                  onClick={() => submitRecallRequest(p.order_id, p.order_item_id, "exchange")}
                >
                  무상 새 제품 교환
                </button>
                <button
                  type="button"
                  className="btn btn-primary"
                  onClick={() => submitRecallRequest(p.order_id, p.order_item_id, "refund")}
                >
                  전액 환불 접수
                </button>
              </>
            )}
          </div>
        </div>
      );
    }

    return null;
  };

  const cartCount = (cart.items || []).reduce((acc, i) => acc + i.quantity, 0);

  return (
    <div>
      <header className="topbar">
        <div className="brand">
          <div className="brand-mark">G</div>
          <div>
            <h1>GuogleShop</h1>
            <span>구오글스토어 공식 온라인몰</span>
          </div>
        </div>

        <div className="controls">
          <select
            className="select-pill"
            value={actor.is_authenticated ? actor.actor_id : "guest"}
            onChange={(e) => handlePersonaChange(e.target.value)}
            aria-label="데모 고객 페르소나 선택"
          >
            <option value="guest">비회원 (Guest · 강남 06134)</option>
            {(meta.demo_customers || []).map((c) => (
              <option key={c.customer_id} value={c.customer_id}>
                {c.display_name} ({c.membership_tier.toUpperCase()} · {c.default_region === "jeju" ? "제주 " : ""}{c.default_postal_code})
              </option>
            ))}
          </select>

          <select
            className="select-pill"
            value={channelId}
            onChange={(e) => handleChannelChange(e.target.value)}
            aria-label="O4O 채널 선택"
          >
            {(meta.channels || []).map((ch) => (
              <option key={ch.channel_id} value={ch.channel_id}>
                {ch.channel_name}
              </option>
            ))}
          </select>

          <button className="btn" onClick={() => setDrawerTab("orders")}>
            주문/CS ({orders.length})
          </button>
          <button className="btn btn-primary" onClick={() => setDrawerTab("cart")}>
            장바구니 ({cartCount})
          </button>
        </div>
      </header>

      <main className="layout">
        <section className="panel">
          <div className="catalog-toolbar">
            <div className="tabs">
              {[
                ["", "전체"],
                ["electronics", "가전"],
                ["living", "리빙"],
                ["beauty", "뷰티"],
              ].map(([val, label]) => (
                <button
                  key={val}
                  className={`tab ${category === val ? "active" : ""}`}
                  onClick={() => {
                    setCategory(val);
                    loadProducts(searchText, val, channelId);
                  }}
                >
                  {label}
                </button>
              ))}
            </div>
            <form
              onSubmit={(e) => {
                e.preventDefault();
                loadProducts(searchText, category, channelId);
              }}
              style={{ display: "flex", gap: 6 }}
            >
              <input
                className="search-input"
                value={searchText}
                onChange={(e) => setSearchText(e.target.value)}
                placeholder="상품 검색 (예: 집들이, 청소기, 핸드크림)"
              />
              <button className="btn" type="submit">
                검색
              </button>
            </form>
          </div>

          <div className="product-grid">
            {products.map((p) => {
              const firstV = (p.available_variants || [])[0] || (p.all_variants || [])[0];
              const chStock = firstV ? Number(firstV.stock_by_channel?.[channelId] || 0) : 0;
              return (
                <article className="product-card" key={p.sku_id}>
                  <div>
                    <ProductThumb
                      categoryL1={p.category_l1}
                      categoryL2={p.category_l2}
                      isRecalled={p.is_recalled}
                      giftWrap={p.gift_wrapping_available}
                    />
                    <div className="product-meta" style={{ marginBottom: 4 }}>
                      <span>★ {p.rating_avg}</span>
                      {p.monthly_sales_count > 0 && <span>월 {p.monthly_sales_count.toLocaleString("ko-KR")}+ 구매</span>}
                    </div>
                    <h3>{p.product_name}</h3>
                    {p.specs_summary && (
                      <div style={{ fontSize: 11.5, color: "var(--muted)", marginTop: 3 }}>
                        {p.specs_summary}
                      </div>
                    )}
                    <div className="product-meta" style={{ marginTop: 6 }}>
                      <span className={`badge ${chStock > 0 ? "badge-green" : "badge-red"}`}>
                        {chStock > 0 ? `재고 ${chStock}` : "선택 채널 품절"}
                      </span>
                      {p.shipping_badge && <span className="badge badge-blue">{p.shipping_badge}</span>}
                    </div>
                  </div>
                  <div className="price-row">
                    <span className="price">{fmt(p.list_price_krw)}</span>
                    <button
                      className="btn btn-sm"
                      disabled={!firstV || chStock <= 0 || p.is_recalled}
                      onClick={() => firstV && addToCart(firstV.variant_id, 1)}
                    >
                      {p.is_recalled ? "판매 중단(리콜)" : "담기"}
                    </button>
                  </div>
                </article>
              );
            })}
          </div>
        </section>

        <aside className="panel copilot-panel">
          <div className="copilot-header">
            <h2>AI 쇼핑 어시스턴트</h2>
            <span className="badge badge-green">실시간 재고·결제 연동</span>
          </div>

          <div className="quick-chips">
            {QUICK_PROMPTS.map((q) => (
              <button key={q} className="chip" onClick={() => sendChat(q)}>
                {q}
              </button>
            ))}
          </div>

          <div className="chat-stream">
            {messages.map((m, i) => (
              <div key={i} style={{ display: "flex", flexDirection: "column" }}>
                {m.role === "assistant" && m.statusLabel && (
                  <div className="stream-status-pill">{m.statusLabel}</div>
                )}
                {(m.text || m.role === "user" || (!m.statusLabel && (m.cards || []).length === 0)) && (
                  <div className={`msg ${m.role}`}>{m.text || (chatBusy ? "응답 생성 중..." : "")}</div>
                )}
                {(m.cards || []).map((card, cIdx) => renderCard(card, cIdx))}
              </div>
            ))}
            <div ref={chatEndRef} />
          </div>

          <form
            className="chat-form"
            onSubmit={(e) => {
              e.preventDefault();
              sendChat();
            }}
          >
            <input
              value={chatInput}
              onChange={(e) => setChatInput(e.target.value)}
              placeholder="예산, 매장 픽업, 후기 비교, 반품 문의를 입력해 보세요"
              disabled={chatBusy}
            />
            <button className="btn btn-primary" type="submit" disabled={chatBusy}>
              전송
            </button>
          </form>
        </aside>
      </main>

      {drawerTab && (
        <div className="drawer-backdrop">
          <button
            type="button"
            className="drawer-scrim"
            aria-label="드로어 닫기"
            onClick={() => setDrawerTab(null)}
          />
          <aside className="drawer">
            <div style={{ display: "flex", justifyContent: "space-between", alignItems: "center" }}>
              <h2 style={{ margin: 0, fontSize: 17 }}>
                {drawerTab === "cart" ? "장바구니" : "내 주문 및 셀프 CS"}
              </h2>
              <button className="btn btn-sm" onClick={() => setDrawerTab(null)}>
                닫기
              </button>
            </div>

            {drawerTab === "cart" ? (
              <>
                {(cart.items || []).length === 0 ? (
                  <p style={{ color: "var(--muted)", fontSize: 13 }}>장바구니가 비어 있습니다.</p>
                ) : (
                  <>
                    {(cart.items || []).map((item) => (
                      <div className="mini-item" key={item.variant_id}>
                        <div>
                          <strong>{item.product_name}</strong>
                          <div className="product-meta">
                            <span>{item.option_name}</span>
                            <span>{fmt(item.unit_price_krw)}</span>
                          </div>
                        </div>
                        <div style={{ display: "flex", alignItems: "center", gap: 6 }}>
                          <button className="btn btn-sm" onClick={() => updateCartQty(item.variant_id, item.quantity - 1)}>
                            -
                          </button>
                          <span>{item.quantity}</span>
                          <button className="btn btn-sm" onClick={() => updateCartQty(item.variant_id, item.quantity + 1)}>
                            +
                          </button>
                        </div>
                      </div>
                    ))}
                    {cart.quote && (
                      <div className="summary-box">
                        <div className="summary-line">
                          <span>상품 금액</span>
                          <span>{fmt(cart.quote.subtotal_krw)}</span>
                        </div>
                        <div className="summary-line">
                          <span>자동 최적 쿠폰 ({cart.quote.coupon_code || "없음"})</span>
                          <span>-{fmt(cart.quote.coupon_discount_krw)}</span>
                        </div>
                        <div className="summary-line">
                          <span>배송비 (우편번호 {postalCode})</span>
                          <span>{fmt(cart.quote.shipping_fee_krw + cart.quote.remote_surcharge_krw)}</span>
                        </div>
                        {cart.quote.free_shipping_gap_krw > 0 && (
                          <div className="badge badge-blue">
                            {fmt(cart.quote.free_shipping_gap_krw)} 추가 시 무료배송 (50,000원 기준)
                          </div>
                        )}
                        <div className="summary-line summary-total">
                          <span>최종 결제 예정액</span>
                          <span>{fmt(cart.quote.final_payable_krw)}</span>
                        </div>
                        <div style={{ display: "flex", gap: 8, marginTop: 8 }}>
                          <button
                            type="button"
                            className="btn"
                            style={{ flex: 1 }}
                            disabled={checkoutBusy}
                            onClick={() => executeCheckout(cart.quote.cart_hash, cart.quote.coupon_code, { autoCapture: false })}
                          >
                            재고 선점 (결제 대기)
                          </button>
                          <button
                            type="button"
                            className="btn btn-primary"
                            style={{ flex: 1 }}
                            disabled={checkoutBusy}
                            onClick={() => executeCheckout(cart.quote.cart_hash, cart.quote.coupon_code, { autoCapture: true })}
                          >
                            {checkoutBusy ? "결제 처리 중..." : "결제 확정하기"}
                          </button>
                        </div>
                      </div>
                    )}
                  </>
                )}
              </>
            ) : (
              <>
                {!actor.is_authenticated ? (
                  <p style={{ color: "var(--muted)", fontSize: 13 }}>
                    상단에서 데모 고객으로 로그인하면 본인 주문 내역과 반품/리콜 셀프 CS를 확인할 수 있습니다.
                  </p>
                ) : orders.length === 0 ? (
                  <p style={{ color: "var(--muted)", fontSize: 13 }}>주문 내역이 없습니다.</p>
                ) : (
                  orders.map((ord) => (
                    <div className="ui-card" key={ord.order_id}>
                      <div className="ui-card-title">
                        <span>{ord.order_id}</span>
                        <span
                          className={`badge ${
                            ord.status === "RESERVED"
                              ? "badge-warn"
                              : ord.status === "CANCELLED" || ord.status === "EXPIRED"
                                ? "badge-red"
                                : "badge-green"
                          }`}
                        >
                          {ORDER_STATUS_LABELS[ord.status] || ord.status}
                        </span>
                      </div>
                      <div className="product-meta" style={{ marginBottom: 6 }}>
                        <span>결제액 {fmt(ord.final_paid_krw)}</span>
                        {ord.coupon_code && <span>쿠폰 {ord.coupon_code}</span>}
                        {ord.status === "RESERVED" && ord.reservation_expires_at && (
                          <span>선점 만료 {formatKstTime(ord.reservation_expires_at)} KST</span>
                        )}
                      </div>
                      {ord.status === "RESERVED" && (
                        <div style={{ display: "flex", gap: 8, marginBottom: 8 }}>
                          <button
                            type="button"
                            className="btn btn-primary btn-sm"
                            disabled={checkoutBusy}
                            onClick={() => completePgAction(ord.order_id, "approve")}
                          >
                            결제 승인 완료
                          </button>
                          <button
                            type="button"
                            className="btn btn-sm"
                            disabled={checkoutBusy}
                            onClick={() => completePgAction(ord.order_id, "cancel")}
                          >
                            결제 취소 (재고·쿠폰 복원)
                          </button>
                        </div>
                      )}
                      {(ord.items || []).map((it) => (
                        <div className="mini-item" key={it.order_item_id} style={{ marginBottom: 6 }}>
                          <div>
                            <strong>{it.product_name}</strong>
                            <div className="product-meta">
                              <span>{it.sku_id}</span>
                              <span>{fmt(it.line_total_krw)}</span>
                            </div>
                          </div>
                          <button
                            type="button"
                            className="btn btn-sm"
                            onClick={() => {
                              setDrawerTab(null);
                              sendChat(
                                it.sku_id === "SKU-ELEC-001"
                                  ? `${ord.order_id} 무선청소기 Pro 리콜 교환/환불 접수하고 싶어`
                                  : `${ord.order_id}에서 ${it.product_name}(${it.sku_id}) 단순변심 부분 반품 환불액 알려줘`
                              );
                            }}
                          >
                            반품/리콜 문의
                          </button>
                        </div>
                      ))}
                    </div>
                  ))
                )}
              </>
            )}
          </aside>
        </div>
      )}

      {toast && <div className="toast">{toast}</div>}
    </div>
  );
}
