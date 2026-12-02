/* Case studies: pick a study, pick a run, read the transcript or browse its files. */
(function () {
  "use strict";
  const { api, h, formatSize } = window.RA;
  const list = document.getElementById("cs-list");
  const detail = document.getElementById("cs-detail");
  const state = { studies: [], study: 0, run: 0, view: "transcript" };

  function fileTable(title, files) {
    if (!files.length) return null;
    return h("div", { class: "file-group" }, [
      h("h3", { text: title + " (" + files.length + ")" }),
      h("table", { class: "table" }, [
        h("thead", {}, h("tr", {}, [h("th", { text: "File" }), h("th", { class: "num", text: "Size" })])),
        h("tbody", {}, files.map((f) => h("tr", {}, [
          h("td", { style: "overflow-wrap:anywhere" }, h("a", { href: "/case-files/" + f.path.split("/").map(encodeURIComponent).join("/"), text: f.name })),
          h("td", { class: "num", text: formatSize(f.size) }),
        ]))),
      ]),
    ]);
  }

  function renderList() {
    list.replaceChildren(...state.studies.map((study, index) => h("button", {
      class: "cs-item", type: "button", role: "tab", "aria-selected": String(index === state.study),
      onclick: () => { state.study = index; state.run = 0; state.view = "transcript"; render(); },
    }, [h("b", { text: study.title }), h("span", { text: study.kicker })])));
  }

  function renderDetail() {
    const study = state.studies[state.study];
    const run = study.runs[state.run];
    const head = h("div", { class: "cs-head" }, [
      h("h2", { text: study.title }),
      h("p", { text: study.summary }),
      study.source ? h("p", { class: "hint" }, ["Based on: ", h("a", { href: study.source.url, target: "_blank", rel: "noopener noreferrer", text: study.source.label })]) : null,
    ]);
    const runs = study.runs.length > 1 ? h("div", { class: "cs-runs", role: "tablist", "aria-label": "Stages" }, study.runs.map((r, index) => h("button", {
      type: "button", role: "tab", "aria-selected": String(index === state.run), text: r.label,
      onclick: () => { state.run = index; render(); },
    }))) : null;
    const views = h("div", { class: "cs-views" }, [
      h("button", { class: "btn btn-sm", type: "button", "aria-pressed": String(state.view === "transcript"), text: "Transcript", onclick: () => { state.view = "transcript"; renderDetail(); } }),
      h("button", { class: "btn btn-sm", type: "button", "aria-pressed": String(state.view === "files"), text: "Files (" + (run.inputs.length + run.outputs.length) + ")", onclick: () => { state.view = "files"; renderDetail(); } }),
      run.transcript ? h("a", { class: "btn btn-sm btn-quiet", href: run.transcript, target: "_blank", rel: "noopener noreferrer", text: "Open transcript in a new tab" }) : null,
    ]);
    let body;
    if (state.view === "transcript") {
      body = run.transcript
        // No allow-same-origin: the archived page is shown without access to this site's session.
        ? h("iframe", { class: "transcript-frame", src: run.transcript, title: study.title + " transcript", sandbox: "allow-scripts allow-popups" })
        : h("p", { class: "muted", text: "The transcript for this run is not available." });
    } else {
      body = h("div", {}, [fileTable("Input files", run.inputs), fileTable("Output files", run.outputs)]);
    }
    detail.replaceChildren(...[head, runs, views, body].filter(Boolean));
  }

  function render() { renderList(); renderDetail(); }

  api("/api/case-studies").then((studies) => {
    state.studies = studies;
    const wanted = location.hash.slice(1);
    const found = studies.findIndex((s) => s.id === wanted);
    if (found >= 0) state.study = found;
    render();
  }).catch((error) => { detail.textContent = error.message; });
})();
