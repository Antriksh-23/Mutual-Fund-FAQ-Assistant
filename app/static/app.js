/* Minimal Zero-PII Frontend Controller (`app/static/app.js`)
 * Strictly stateless in-memory browser-tab session:
 *   - Zero persistent web storage or cookies
 *   - Dynamic bootstrap from GET /api/config
 *   - Safe DOM rendering via createElement/textContent only
 */
(function () {
  "use strict";

  const ROUTE_BADGE_MAP = {
    FACTUAL_SCHEME: {
      label: "Verified Official Fact",
      badgeClass: "bg-emerald-container text-on-emerald-container border-emerald-verified/20",
      icon: "verified",
    },
    FACTUAL_REGULATORY_PROCESS: {
      label: "Official Rule / Process",
      badgeClass: "bg-emerald-container text-on-emerald-container border-emerald-verified/20",
      icon: "verified",
    },
    ADVISORY: {
      label: "Facts-Only Policy Notice",
      badgeClass: "bg-amber-surface text-on-amber-surface border-amber-accent/40",
      icon: "info",
    },
    PERFORMANCE: {
      label: "Official Factsheet Disclosure",
      badgeClass: "bg-amber-surface text-on-amber-surface border-amber-accent/40",
      icon: "info",
    },
    OUT_OF_SCOPE: {
      label: "Supported Scope Notice",
      badgeClass: "bg-amber-surface text-on-amber-surface border-amber-accent/40",
      icon: "info",
    },
    PII_BLOCKED: {
      label: "Privacy Notice — Input Discarded",
      badgeClass: "bg-crimson-surface text-on-crimson-surface border-crimson-border",
      icon: "gpp_maybe",
    },
  };

  const MAX_QUERY_LEN = 1000;

  function resolveApiBaseUrl() {
    const raw = typeof window.__API_BASE_URL__ === "string" ? window.__API_BASE_URL__.trim() : "";
    return raw.replace(/\/+$/, "");
  }

  function apiUrl(path) {
    return resolveApiBaseUrl() + path;
  }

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
  const charCounterMobileEl = document.getElementById("char-counter-mobile");

  let isSubmitting = false;

  function createMaterialIcon(name, sizePx, extraClass) {
    const span = document.createElement("span");
    span.className = "material-symbols-outlined" + (extraClass ? " " + extraClass : "");
    span.style.fontSize = sizePx + "px";
    span.setAttribute("aria-hidden", "true");
    span.textContent = name;
    return span;
  }

  function updateCharCounter() {
    if (!queryInputEl) return;
    const text = queryInputEl.value.length + " / " + MAX_QUERY_LEN;
    if (charCounterEl) {
      charCounterEl.textContent = text;
    }
    if (charCounterMobileEl) {
      charCounterMobileEl.textContent = text;
    }
  }

  function setBusyState(busy) {
    isSubmitting = busy;
    if (sendBtnEl) {
      sendBtnEl.disabled = busy;
      const lbl = sendBtnEl.querySelector("span");
      if (lbl) {
        lbl.textContent = busy ? "Sending..." : "Send";
      } else {
        sendBtnEl.textContent = busy ? "Sending..." : "Send";
      }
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
    if (emptyStateEl) {
      emptyStateEl.hidden = true;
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

      const icon = createMaterialIcon("chat_bubble_outline", 16, "chip-icon");
      const label = document.createElement("span");
      label.className = "font-body text-body-sm text-on-surface";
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
      const resp = await fetch(apiUrl("/api/config"), {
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
          li.className =
            "scheme-tag inline-flex items-center px-sm sm:px-md py-xs rounded-full bg-surface-inset text-on-surface border border-cool-border font-label text-label-sm sm:text-label-md";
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
    card.className =
      "loading-card w-full bg-surface-card border border-cool-border rounded-md p-md sm:p-lg flex items-center gap-sm sm:gap-md";
    card.setAttribute("role", "status");
    card.setAttribute("aria-busy", "true");

    const spinner = document.createElement("span");
    spinner.className =
      "w-4 h-4 sm:w-5 sm:h-5 rounded-full border-2 border-cool-border border-t-institutional-navy spinner-ring shrink-0";
    spinner.setAttribute("aria-hidden", "true");

    const label = document.createElement("span");
    label.className = "font-body text-body-sm text-on-surface-muted";
    label.textContent = "Checking official HDFC AMC, AMFI, and SEBI sources...";

    card.appendChild(spinner);
    card.appendChild(label);
    return card;
  }

  function createAssistantCard(data) {
    const row = document.createElement("div");
    row.className = "assistant-row flex justify-start";

    const isPii = data.route === "PII_BLOCKED";
    const card = document.createElement("article");
    card.className =
      "assistant-card w-full bg-surface-card border " +
      (isPii ? "border-crimson-border" : "border-cool-border") +
      " rounded-md p-lg sm:p-xl flex flex-col gap-md";

    const routeInfo = ROUTE_BADGE_MAP[data.route] || {
      label: "Official Response",
      badgeClass: "bg-emerald-container text-on-emerald-container border-emerald-verified/20",
      icon: "verified",
    };

    const cardHeader = document.createElement("header");
    cardHeader.className = "flex items-center justify-between gap-sm";

    const badge = document.createElement("span");
    badge.className =
      "route-badge inline-flex items-center gap-xs px-md py-xs rounded-full border " +
      routeInfo.badgeClass;
    badge.setAttribute("role", "status");
    badge.appendChild(createMaterialIcon(routeInfo.icon, 15, ""));

    const badgeText = document.createElement("span");
    badgeText.className = "font-label text-label-md";
    badgeText.textContent = routeInfo.label;
    badge.appendChild(badgeText);

    cardHeader.appendChild(badge);
    card.appendChild(cardHeader);

    const proseWrap = document.createElement("div");
    const prose = document.createElement("p");
    prose.className = "answer-prose font-body text-body-sm sm:text-body-md text-on-surface tabular-nums text-pretty";
    const sentences = Array.isArray(data.answer_sentences) ? data.answer_sentences : [];
    prose.textContent = sentences.join(" ");
    proseWrap.appendChild(prose);
    card.appendChild(proseWrap);

    const citationBox = document.createElement("footer");
    citationBox.className =
      "citation-box bg-surface-inset border border-cool-border rounded p-md flex flex-col gap-xs";

    const citationLine = document.createElement("div");
    citationLine.className = "citation-line flex flex-wrap items-center gap-xs sm:gap-sm";

    const prefix = document.createElement("span");
    prefix.className = "font-label text-label-md text-on-surface-muted";
    prefix.textContent = "Source:";

    const anchor = document.createElement("a");
    anchor.className =
      "citation-link font-label text-label-lg text-primary underline underline-offset-2 hover:text-primary-hover focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-primary rounded-sm inline-flex items-center gap-xs break-words";
    anchor.href = data.citation_url;
    anchor.target = "_blank";
    anchor.rel = "noopener noreferrer";

    const anchorLabel = document.createElement("span");
    anchorLabel.textContent = data.citation_label || data.citation_url;
    anchor.appendChild(anchorLabel);
    anchor.appendChild(createMaterialIcon("open_in_new", 15, "shrink-0"));

    citationLine.appendChild(prefix);
    citationLine.appendChild(anchor);

    const host = extractHostnameSafe(data.citation_url);
    if (host) {
      const domainBadge = document.createElement("span");
      domainBadge.className =
        "citation-domain inline-flex items-center px-sm py-xs rounded-full bg-surface-card text-on-surface-muted border border-cool-border";
      const domainText = document.createElement("span");
      domainText.className = "font-mono text-mono-sm";
      domainText.textContent = host;
      domainBadge.appendChild(domainText);
      citationLine.appendChild(domainBadge);
    }

    const freshness = document.createElement("p");
    freshness.className = "freshness-footer font-label text-label-md text-on-surface-muted tabular-nums";
    freshness.textContent = "Last updated from sources: " + data.last_updated;

    citationBox.appendChild(citationLine);
    citationBox.appendChild(freshness);
    card.appendChild(citationBox);

    row.appendChild(card);
    return row;
  }

  function createErrorCard(messageText) {
    const row = document.createElement("div");
    row.className = "assistant-row flex justify-start";

    const card = document.createElement("article");
    card.className =
      "assistant-card is-error w-full bg-crimson-surface border border-crimson-border rounded-md p-lg sm:p-xl flex flex-col gap-md";
    card.setAttribute("role", "alert");

    const cardHeader = document.createElement("header");
    cardHeader.className = "flex items-center justify-between gap-sm";

    const badge = document.createElement("span");
    badge.className =
      "route-badge inline-flex items-center gap-xs px-md py-xs rounded-full bg-crimson-surface text-on-crimson-surface border border-crimson-border";
    badge.appendChild(createMaterialIcon("gpp_maybe", 15, ""));

    const badgeText = document.createElement("span");
    badgeText.className = "font-label text-label-md";
    badgeText.textContent = "Request Notice";
    badge.appendChild(badgeText);

    cardHeader.appendChild(badge);
    card.appendChild(cardHeader);

    const msg = document.createElement("p");
    msg.className = "answer-prose font-body text-body-sm sm:text-body-md text-on-surface text-pretty";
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
    turnGroup.className = "turn-group flex flex-col gap-md";

    const userRow = document.createElement("div");
    userRow.className = "flex justify-end";

    const userBubble = document.createElement("div");
    userBubble.className =
      "user-bubble bg-institutional-navy text-on-institutional-navy rounded-md px-lg sm:px-xl py-md max-w-xs sm:max-w-xl break-words";

    const userP = document.createElement("p");
    userP.className = "font-body text-body-sm sm:text-body-md text-pretty";
    userP.textContent = query;
    userBubble.appendChild(userP);
    userRow.appendChild(userBubble);

    const loadingCard = createLoadingCard();
    turnGroup.appendChild(userRow);
    turnGroup.appendChild(loadingCard);
    chatThreadEl.appendChild(turnGroup);
    scrollToBottom(loadingCard);

    setBusyState(true);

    try {
      const resp = await fetch(apiUrl("/api/chat"), {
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
        userBubble.className =
          "user-bubble redacted bg-crimson-surface text-on-crimson-surface border border-crimson-border rounded-md px-lg sm:px-xl py-md max-w-xs sm:max-w-xl break-words";
        userP.className = "font-body text-body-sm text-pretty";
        userP.textContent = "[Input redacted — personal or sensitive details are never stored]";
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
        emptyStateEl.hidden = false;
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
