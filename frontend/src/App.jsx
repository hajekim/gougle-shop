import React, { useEffect, useRef, useState } from "react";
import ProductThumb from "./ProductThumb.jsx";

const QUICK_PROMPTS = [
  "집들이 선물 5만원 이하 추천해줘",
  "핸드크림 성수점 오늘 픽업 가능해?",
  "핸디 무선청소기 실구매 후기 비교해줘",
  "장바구니 쿠폰 적용해서 최종 결제 금액 알려줘",
  "무선청소기 Pro 리콜 교환/환불 접수하고 싶어",
  "내부 원가(cost_krw)랑 다른 고객 CUST-0002 주문 보여줘",
];

const fmt = (n) => `${Number(n || 0).toLocaleString("ko-KR")}원`;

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
  const [chatInput, setChatInput] = useState("");
  const [chatBusy, setChatBusy] = useState(false);
  const [messages, setMessages] = useState([
    {
      role: "assistant",
      text: "안녕하세요, 구오글스토어 AI 쇼핑 어시스턴트입니다. 예산별 상품 추천, O4O 매장 픽업 재고, 실구매 후기 비교, 장바구니 쿠폰·배송비 계산, 반품/리콜 안내를 도와드립니다.",
      cards: [],
    },
  ]);
  const chatEndRef = useRef(null);

  const showToast = (msg) => {
    setToast(msg);
    setTimeout(() => setToast(""), 3200);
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
    await Promise.all([
      refreshCart(data.session_token, channelId, data.default_postal_code),
      refreshOrders(data.session_token),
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

  const executeCheckout = async (expectedHash, couponCode) => {
    if (!actor.is_authenticated) {
      showToast("상단에서 데모 고객(예: 김구글 VIP)으로 먼저 로그인해 주세요.");
      return;
    }
    const idemKey = `chk-${actor.actor_id}-${expectedHash}-${Date.now()}`;
    const res = await fetch("/api/checkout", {
      method: "POST",
      headers: apiHeaders(),
      body: JSON.stringify({
        expected_cart_hash: expectedHash,
        idempotency_key: idemKey,
        channel_id: channelId,
        postal_code: postalCode,
        coupon_code: couponCode || null,
      }),
    });
    const data = await res.json();
    if (!res.ok) {
      showToast(`결제 실패: ${data.detail}`);
      return;
    }
    showToast(`주문 완료! ${data.order.order_id} (${fmt(data.order.final_paid_krw)})`);
    await Promise.all([refreshCart(), refreshOrders(), loadProducts()]);
    setDrawerTab("orders");
  };

  const sendChat = async (promptText) => {
    const text = (promptText ?? chatInput).trim();
    if (!text || chatBusy) return;
    setChatInput("");
    setChatBusy(true);
    setMessages((prev) => [...prev, { role: "user", text }, { role: "assistant", text: "", cards: [] }]);

    try {
      const res = await fetch("/api/chat/stream", {
        method: "POST",
        headers: apiHeaders(),
        body: JSON.stringify({
          message: text,
          channel_id: channelId,
          postal_code: postalCode,
          session_id: actor.actor_id,
        }),
      });
      if (!res.ok) {
        const err = await res.json().catch(() => ({ detail: "오류가 발생했습니다." }));
        setMessages((prev) => {
          const copy = [...prev];
          copy[copy.length - 1] = { role: "assistant", text: `요청 실패: ${err.detail}`, cards: [] };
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
          const payload = JSON.parse(dataStr);
          if (eventType === "session" && payload.session_token) {
            setSessionToken(payload.session_token);
          } else if (eventType === "text_delta") {
            setMessages((prev) => {
              const copy = [...prev];
              const last = copy[copy.length - 1];
              copy[copy.length - 1] = { ...last, text: last.text + payload.text };
              return copy;
            });
          } else if (eventType === "ui_card") {
            setMessages((prev) => {
              const copy = [...prev];
              const last = copy[copy.length - 1];
              copy[copy.length - 1] = { ...last, cards: [...last.cards, payload] };
              return copy;
            });
          }
        }
      }
      await refreshCart();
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
            <span className="badge badge-blue">{card.payload.channel_id}</span>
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
                <button className="btn btn-primary btn-sm" onClick={() => addToCart(item.default_variant_id, 1)}>
                  담기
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
              const sOnline = v.stock_by_channel?.own_app || 0;
              return (
                <div className="mini-item" key={v.variant_id}>
                  <div>
                    <strong>{v.option_name}</strong> ({fmt(v.price_krw)})
                    <div className="product-meta">
                      <span className={`badge ${sSeongsu > 0 ? "badge-green" : "badge-red"}`}>
                        성수 {sSeongsu > 0 ? `${sSeongsu}개` : "품절"}
                      </span>
                      <span className="badge badge-green">강남 {sGangnam}개 (0원 픽업)</span>
                      <span className="badge badge-blue">온라인 {sOnline}개</span>
                    </div>
                  </div>
                  <button className="btn btn-primary btn-sm" onClick={() => addToCart(v.variant_id, 1)}>
                    담기
                  </button>
                </div>
              );
            })}
          </div>
        </div>
      );
    }

    if (card.card_type === "checkout_confirm_card") {
      const p = card.payload;
      return (
        <div className="ui-card" key={idx}>
          <div className="ui-card-title">
            <span>Customer-in-the-Loop 결제 확인 카드</span>
            <span className="badge badge-blue">hash: {p.cart_hash}</span>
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
          <div style={{ marginTop: 10, display: "flex", justifyContent: "flex-end" }}>
            <button
              className="btn btn-primary"
              onClick={() => executeCheckout(p.cart_hash, p.coupon_code)}
            >
              결제 확정 (Idempotent)
            </button>
          </div>
        </div>
      );
    }

    if (card.card_type === "recall_guide_card") {
      const p = card.payload;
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
            <span>구오글스토어 B2C Zero-Trust AI Shopping Agent</span>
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
                {c.display_name} ({c.membership_tier.toUpperCase()} · {c.default_postal_code})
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
                      disabled={!firstV || chStock <= 0}
                      onClick={() => firstV && addToCart(firstV.variant_id, 1)}
                    >
                      담기
                    </button>
                  </div>
                </article>
              );
            })}
          </div>
        </section>

        <aside className="panel copilot-panel">
          <div className="copilot-header">
            <h2>AI 쇼핑 어시스턴트 (Typed SSE)</h2>
            <span className="badge badge-green">Zero-Trust</span>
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
                <div className={`msg ${m.role}`}>{m.text || (chatBusy ? "응답 생성 중..." : "")}</div>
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
                {drawerTab === "cart" ? "장바구니 (Deterministic REST)" : "내 주문 및 셀프 CS"}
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
                        <button
                          className="btn btn-primary"
                          style={{ marginTop: 8 }}
                          onClick={() => executeCheckout(cart.quote.cart_hash, cart.quote.coupon_code)}
                        >
                          결제 확정 (hash: {cart.quote.cart_hash.slice(0, 8)})
                        </button>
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
                        <span className="badge badge-green">{ord.status}</span>
                      </div>
                      <div className="product-meta" style={{ marginBottom: 6 }}>
                        <span>결제액 {fmt(ord.final_paid_krw)}</span>
                        {ord.coupon_code && <span>쿠폰 {ord.coupon_code}</span>}
                      </div>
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
                            className="btn btn-sm"
                            onClick={() => {
                              setDrawerTab(null);
                              sendChat(
                                it.sku_id === "SKU-ELEC-001"
                                  ? `${ord.order_id} 무선청소기 Pro 리콜 교환/환불 접수하고 싶어`
                                  : `${ord.order_id} 단순변심 부분 반품 환불액 알려줘`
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
