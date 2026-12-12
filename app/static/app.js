/* Minimal Zero-PII Frontend Controller (`app/static/app.js`)
 * Strictly stateless in-memory browser-tab session:
 *   - Zero persistent web storage or cookies
 *   - Dynamic bootstrap from GET /api/config
 *   - Safe DOM rendering via createElement/textContent only
 */
(function () {
  "use strict";

  const SVG_NS = "http://www.w3.org/2000/svg";

  const ROUTE_BADGE_MAP = {
    FACTUAL_SCHEME: { label: "Verified Official Fact", cls: "factual", icon: "verified" },
    FACTUAL_REGULATORY_PROCESS: { label: "Official Rule / Process", cls: "factual", icon: "verified" },
    ADVISORY: { label: "Facts-Only Policy Notice", cls: "policy", icon: "info" },
    PERFORMANCE: { label: "Official Factsheet Disclosure", cls: "policy", icon: "info" },
    OUT_OF_SCOPE: { label: "Supported Scope Notice", cls: "policy", icon: "info" },
    PII_BLOCKED: { label: "Privacy Notice — Input Discarded", cls: "pii", icon: "gpp_maybe" },
  };

  const MAX_QUERY_LEN = 1000;

  const disclaimerEl = document.getElementById("disclaimer-text");
  const corpusAsOfEl = document.getElementById("corpus-as-of");
  const welcomeEl = document.getElementById("welcome-message");
  const schemesListEl = document.getElementById("supported-schemes-list");
  const exampleChipsEl = document.getElementById("example-chips");
  const chatThreadEl = document.getElementById("chat-thread");
  const emptyStateEl = document.getElementById("empty-state");
  const chatFormEl = document.getElementById("chat-form");
  const queryInputEl = document.getElementById("query-input");
  const sendBtnEl = document.getElementById("send-btn");
  const clearBtnEl = document.getElementById("clear-btn");
  const charCounterEl = document.getElementById("char-counter");

  let isSubmitting = false;

  function createSvgIcon(kind, className) {
    const svg = document.createElementNS(SVG_NS, "svg");
    svg.setAttribute("viewBox", "0 0 20 20");
    svg.setAttribute("aria-hidden", "true");
    svg.setAttribute("class", className);

    if (kind === "chat") {
      svg.setAttribute("fill", "none");
      svg.setAttribute("stroke", "currentColor");
      svg.setAttribute("stroke-width", "1.7");
      const path = document.createElementNS(SVG_NS, "path");
      path.setAttribute(
        "d",
        "M4.5 5.5h11a1.5 1.5 0 011.5 1.5v6a1.5 1.5 0 01-1.5 1.5H8l-3.5 2.5v-2.5H4.5A1.5 1.5 0 013 13V7a1.5 1.5 0 011.5-1.5z"
      );
      path.setAttribute("stroke-linejoin", "round");
      svg.appendChild(path);
      return svg;
    }

    if (kind === "open_in_new") {
      svg.setAttribute("fill", "none");
      svg.setAttribute("stroke", "currentColor");
      svg.setAttribute("stroke-width", "1.75");
      const path = document.createElementNS(SVG_NS, "path");
      path.setAttribute(
        "d",
        "M11 4h5v5M16 4l-7 7M14.5 11.5v3.5a1.5 1.5 0 01-1.5 1.5H5a1.5 1.5 0 01-1.5-1.5V7A1.5 1.5 0 015 5.5h3.5"
      );
      path.setAttribute("stroke-linecap", "round");
      path.setAttribute("stroke-linejoin", "round");
      svg.appendChild(path);
      return svg;
    }

    svg.setAttribute("fill", "currentColor");
    const path = document.createElementNS(SVG_NS, "path");
    if (kind === "verified") {
      path.setAttribute("fill-rule", "evenodd");
      path.setAttribute("clip-rule", "evenodd");
      path.setAttribute(
        "d",
        "M10 1.75l2.15 1.4 2.53-.15 1.15 2.27 2.27 1.15-.15 2.53L18.25 10l-1.4 2.15.15 2.53-2.27 1.15-1.15 2.27-2.53-.15L10 18.25l-2.15-1.4-2.53.15-1.15-2.27-2.27-1.15.15-2.53L1.75 10l1.4-2.15-.15-2.53 2.27-1.15 1.15-2.27 2.53.15L10 1.75zm3.28 6.53a.75.75 0 00-1.06-1.06L9.25 10.19 7.78 8.72a.75.75 0 00-1.06 1.06l2 2a.75.75 0 001.06 0l3.5-3.5z"
      );
    } else if (kind === "gpp_maybe") {
      path.setAttribute("fill-rule", "evenodd");
      path.setAttribute("clip-rule", "evenodd");
      path.setAttribute(
        "d",
        "M10 2.25a.75.75 0 01.29.058l6.25 2.5A.75.75 0 0117 5.5v4.625c0 3.74-2.55 7.058-6.77 8.103a.75.75 0 01-.46 0C5.55 17.183 3 13.865 3 10.125V5.5a.75.75 0 01.46-.692l6.25-2.5A.75.75 0 0110 2.25zm0 4a.75.75 0 00-.75.75v3.25a.75.75 0 001.5 0V7a.75.75 0 00-.75-.75zm0 7a1 1 0 100-2 1 1 0 000 2z"
      );
    } else {
      path.setAttribute("fill-rule", "evenodd");
      path.setAttribute("clip-rule", "evenodd");
      path.setAttribute(
        "d",
        "M10 18a8 8 0 100-16 8 8 0 000 16zm.75-11.25a.75.75 0 10-1.5 0v.5a.75.75 0 001.5 0v-.5zM9.25 9.5a.75.75 0 000 1.5h.25v2.75a.75.75 0 001.5 0v-3.5A.75.75 0 0010.25 9.5h-1z"
      );
    }
    svg.appendChild(path);
    return svg;
  }

  function updateCharCounter() {
    if (!queryInputEl || !charCounterEl) return;
    const len = queryInputEl.value.length;
    charCounterEl.textContent = len + " / " + MAX_QUERY_LEN;
  }

  function setBusyState(busy) {
    isSubmitting = busy;
    if (sendBtnEl) {
      sendBtnEl.disabled = busy;
      sendBtnEl.textContent = busy ? "Sending..." : "Send";
    }
    if (queryInputEl) {
      queryInputEl.disabled = busy;
    }
    if (exampleChipsEl) {
      const chips = exampleChipsEl.querySelectorAll("button.example-chip");
      chips.forEach(function (btn) {
        btn.disabled = busy;
      });
    }
  }

  function removeEmptyState() {
    if (emptyStateEl && emptyStateEl.parentNode === chatThreadEl) {
      chatThreadEl.removeChild(emptyStateEl);
    }
    if (clearBtnEl) {
      clearBtnEl.hidden = false;
    }
  }

  function extractHostnameSafe(urlStr) {
    try {
      return new URL(urlStr).hostname.replace(/^www\./i, "");
    } catch (_err) {
      return "";
    }
  }

  function formatShortSchemeTag(canonicalName) {
    return canonicalName
      .replace(/\s*-\s*Direct Plan\s*-\s*Growth$/i, " (Direct-Growth)")
      .replace(/Fund of Fund/i, "FoF");
  }

  function renderExampleChips(questions) {
    if (!exampleChipsEl || !Array.isArray(questions) || questions.length === 0) {
      return;
    }
    const buttons = questions.slice(0, 3).map(function (qText) {
      const btn = document.createElement("button");
      btn.type = "button";
      btn.className = "example-chip";
      btn.dataset.question = qText;

      const icon = createSvgIcon("chat", "chip-icon");
      const label = document.createElement("span");
      label.className = "chip-text";
      label.textContent = qText;

      btn.appendChild(icon);
      btn.appendChild(label);
      btn.addEventListener("click", function () {
        if (isSubmitting) return;
        if (queryInputEl) {
          queryInputEl.value = qText;
          updateCharCounter();
        }
        submitQuery(qText);
      });
      return btn;
    });
    exampleChipsEl.replaceChildren.apply(exampleChipsEl, buttons);
  }

  function bindExistingChips() {
    if (!exampleChipsEl) return;
    const existing = exampleChipsEl.querySelectorAll("button.example-chip");
    existing.forEach(function (btn) {
      btn.addEventListener("click", function () {
        if (isSubmitting) return;
        const qText = btn.dataset.question || btn.textContent || "";
        const trimmed = qText.trim();
        if (!trimmed) return;
        if (queryInputEl) {
          queryInputEl.value = trimmed;
          updateCharCounter();
        }
        submitQuery(trimmed);
      });
    });
  }

  async function hydrateConfig() {
    try {
      const resp = await fetch("/api/config", {
        method: "GET",
        headers: { Accept: "application/json" },
        cache: "no-store",
      });
      if (!resp.ok) return;
      const cfg = await resp.json();

      if (disclaimerEl && typeof cfg.disclaimer === "string" && cfg.disclaimer.trim()) {
        disclaimerEl.textContent = cfg.disclaimer.trim();
      }
      if (corpusAsOfEl && typeof cfg.corpus_as_of === "string" && cfg.corpus_as_of.trim()) {
        corpusAsOfEl.textContent = cfg.corpus_as_of.trim();
      }
      if (welcomeEl && typeof cfg.welcome_message === "string" && cfg.welcome_message.trim()) {
        welcomeEl.textContent = cfg.welcome_message.trim();
      }
      if (schemesListEl && Array.isArray(cfg.supported_schemes) && cfg.supported_schemes.length > 0) {
        const items = cfg.supported_schemes.map(function (scheme) {
          const li = document.createElement("li");
          li.className = "scheme-tag";
          li.textContent = formatShortSchemeTag(scheme.canonical_name || scheme.scheme_id || "");
          return li;
        });
        schemesListEl.replaceChildren.apply(schemesListEl, items);
      }
      if (Array.isArray(cfg.example_questions) && cfg.example_questions.length === 3) {
        renderExampleChips(cfg.example_questions);
      }
    } catch (_err) {
      // Static fallback markup remains interactive if config fetch fails briefly
    }
  }

  function createLoadingCard() {
    const card = document.createElement("div");
    card.className = "loading-card";
    card.setAttribute("role", "status");
    card.setAttribute("aria-busy", "true");

    const spinner = document.createElement("span");
    spinner.className = "spinner";
    spinner.setAttribute("aria-hidden", "true");

    const label = document.createElement("span");
    label.textContent = "Checking official HDFC AMC, AMFI, and SEBI sources...";

    card.appendChild(spinner);
    card.appendChild(label);
    return card;
  }

  function createAssistantCard(data) {
    const row = document.createElement("div");
    row.className = "assistant-row";

    const card = document.createElement("article");
    card.className = data.route === "PII_BLOCKED" ? "assistant-card is-pii" : "assistant-card";

    const routeInfo = ROUTE_BADGE_MAP[data.route] || {
      label: "Official Response",
      cls: "factual",
      icon: "verified",
    };

    const cardHeader = document.createElement("header");
    cardHeader.className = "card-header";

    const badge = document.createElement("span");
    badge.className = "route-badge " + routeInfo.cls;
    badge.setAttribute("role", "status");
    badge.appendChild(createSvgIcon(routeInfo.icon, "badge-icon"));

    const badgeText = document.createElement("span");
    badgeText.textContent = routeInfo.label;
    badge.appendChild(badgeText);

    cardHeader.appendChild(badge);
    card.appendChild(cardHeader);

    const prose = document.createElement("p");
    prose.className = "answer-prose";
    const sentences = Array.isArray(data.answer_sentences) ? data.answer_sentences : [];
    prose.textContent = sentences.join(" ");
    card.appendChild(prose);

    const citationBox = document.createElement("footer");
    citationBox.className = "citation-box";

    const citationLine = document.createElement("div");
    citationLine.className = "citation-line";

    const prefix = document.createElement("span");
    prefix.className = "citation-prefix";
    prefix.textContent = "Source:";

    const anchor = document.createElement("a");
    anchor.className = "citation-link";
    anchor.href = data.citation_url;
    anchor.target = "_blank";
    anchor.rel = "noopener noreferrer";

    const anchorLabel = document.createElement("span");
    anchorLabel.textContent = data.citation_label || data.citation_url;
    anchor.appendChild(anchorLabel);
    anchor.appendChild(createSvgIcon("open_in_new", "icon-xs"));

    citationLine.appendChild(prefix);
    citationLine.appendChild(anchor);

    const host = extractHostnameSafe(data.citation_url);
    if (host) {
      const domainBadge = document.createElement("span");
      domainBadge.className = "citation-domain";
      domainBadge.textContent = host;
      citationLine.appendChild(domainBadge);
    }

    const freshness = document.createElement("p");
    freshness.className = "freshness-footer";
    freshness.textContent = "Last updated from sources: " + data.last_updated;

    citationBox.appendChild(citationLine);
    citationBox.appendChild(freshness);
    card.appendChild(citationBox);

    row.appendChild(card);
    return row;
  }

  function createErrorCard(messageText) {
    const row = document.createElement("div");
    row.className = "assistant-row";

    const card = document.createElement("article");
    card.className = "assistant-card is-error";
    card.setAttribute("role", "alert");

    const cardHeader = document.createElement("header");
    cardHeader.className = "card-header";

    const badge = document.createElement("span");
    badge.className = "route-badge pii";
    badge.appendChild(createSvgIcon("gpp_maybe", "badge-icon"));

    const badgeText = document.createElement("span");
    badgeText.textContent = "Request Notice";
    badge.appendChild(badgeText);

    cardHeader.appendChild(badge);
    card.appendChild(cardHeader);

    const msg = document.createElement("p");
    msg.className = "answer-prose";
    msg.textContent = messageText;

    card.appendChild(msg);
    row.appendChild(card);
    return row;
  }

  function scrollToBottom(element) {
    if (element && typeof element.scrollIntoView === "function") {
      element.scrollIntoView({ behavior: "smooth", block: "nearest" });
    }
  }

  async function submitQuery(rawText) {
    const query = (rawText || "").trim();
    if (!query || isSubmitting) return;

    if (query.length > MAX_QUERY_LEN) {
      removeEmptyState();
      const errCard = createErrorCard(
        "Please keep your question under 1,000 characters and avoid sharing personal details."
      );
      chatThreadEl.appendChild(errCard);
      scrollToBottom(errCard);
      return;
    }

    removeEmptyState();

    // Clear input immediately on dispatch so no sensitive draft lingers in the field
    if (queryInputEl) {
      queryInputEl.value = "";
      updateCharCounter();
    }

    const turnGroup = document.createElement("div");
    turnGroup.className = "turn-group";

    const userRow = document.createElement("div");
    userRow.className = "user-row";

    const userBubble = document.createElement("div");
    userBubble.className = "user-bubble";
    userBubble.textContent = query;
    userRow.appendChild(userBubble);

    const loadingCard = createLoadingCard();
    turnGroup.appendChild(userRow);
    turnGroup.appendChild(loadingCard);
    chatThreadEl.appendChild(turnGroup);
    scrollToBottom(loadingCard);

    setBusyState(true);

    try {
      const resp = await fetch("/api/chat", {
        method: "POST",
        headers: {
          "Content-Type": "application/json",
          Accept: "application/json",
        },
        cache: "no-store",
        body: JSON.stringify({ query: query }),
      });

      if (!resp.ok) {
        let safeMsg =
          "The FAQ assistant could not process that request right now. Please try again without entering any personal information.";
        if (resp.status === 503) {
          safeMsg =
            "The verified mutual fund corpus snapshot is currently unavailable. Please verify server health and try again.";
        } else if (resp.status === 422) {
          safeMsg =
            "Please enter a non-empty question under 1,000 characters without personal details.";
        }
        turnGroup.replaceChild(createErrorCard(safeMsg), loadingCard);
        scrollToBottom(turnGroup);
        return;
      }

      const data = await resp.json();
      if (data.route === "PII_BLOCKED") {
        userBubble.className = "user-bubble redacted";
        userBubble.textContent = "[Input redacted — personal or sensitive details are never stored]";
      }
      const assistantCard = createAssistantCard(data);
      turnGroup.replaceChild(assistantCard, loadingCard);
      scrollToBottom(assistantCard);
    } catch (_networkErr) {
      // Do not automatically retry network failures to avoid blindly resending PII-sensitive inputs
      const errCard = createErrorCard(
        "Network error reaching the FAQ server. Request was not retried automatically; please check your connection and try again."
      );
      turnGroup.replaceChild(errCard, loadingCard);
      scrollToBottom(errCard);
    } finally {
      setBusyState(false);
      if (queryInputEl) {
        queryInputEl.focus();
      }
    }
  }

  if (queryInputEl) {
    queryInputEl.addEventListener("input", updateCharCounter);
  }

  if (chatFormEl) {
    chatFormEl.addEventListener("submit", function (event) {
      event.preventDefault();
      if (!queryInputEl) return;
      submitQuery(queryInputEl.value);
    });
  }

  if (clearBtnEl) {
    clearBtnEl.addEventListener("click", function () {
      if (isSubmitting || !chatThreadEl) return;
      if (emptyStateEl) {
        chatThreadEl.replaceChildren(emptyStateEl);
      } else {
        chatThreadEl.replaceChildren();
      }
      clearBtnEl.hidden = true;
      if (queryInputEl) {
        queryInputEl.value = "";
        updateCharCounter();
        queryInputEl.focus();
      }
    });
  }

  bindExistingChips();
  updateCharCounter();
  hydrateConfig();
})();
