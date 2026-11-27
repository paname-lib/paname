/* SPDX-FileCopyrightText: 2026 Pôle d'Expertise de la Régulation Numérique <contact@peren.gouv.fr>
 * SPDX-License-Identifier: LicenseRef-PanameLicense
 */
(() => {
  "use strict";

  // Prerequisites and task restrictions come from the documentation's TOML catalogue.
  // Preserve its three states: unknown answers never establish compatibility.
  function matchingWrapper(catalogue, profile) {
    return catalogue.wrappers.find(item => item.backend === profile.backend && item.tasks.includes(profile.task));
  }

  function evaluate(catalogue, profile) {
    const order = {compatible: 0, needs_information: 1, incompatible: 2};
    const wrapper = matchingWrapper(catalogue, profile);
    const rawAnswer = key => wrapper && catalogue.facts[key].wrapperMethods?.length && !wrapper.signals.includes(key)
      ? false : profile.facts[key];
    return Object.entries(catalogue.attacks)
      .filter(([, spec]) => profile.families.includes(spec.family))
      .map(([name, spec]) => {
        const dependencies = key => [key, ...(spec.conditionalRequires?.[key] || [])];
        const answer = key => {
          const values = dependencies(key).map(rawAnswer);
          return values.includes(false) ? false : values.every(value => value === true) ? true : undefined;
        };
        const unsupported = key => dependencies(key).some(item =>
          catalogue.facts[item].wrapperMethods?.length && !wrapper.signals.includes(item));
        const missing = [], unknown = [], wrapperMissing = [];
        if (!spec.tasks.includes(profile.task)) missing.push("task");
        const groups = [...spec.requires.map(key => [key]), ...spec.any_of];
        for (const group of groups) {
          if (wrapper && group.every(unsupported)) {
            wrapperMissing.push(group);
          }
          if (group.some(key => answer(key) === true)) continue;
          (group.every(key => answer(key) === false) ? missing : unknown).push(group);
        }
        if (!wrapper && groups.some(group => group.every(key => catalogue.facts[key].wrapperMethods?.length))) {
          unknown.push(["wrapper"]);
        }
        return {name, ...spec, missing, unknown, wrapperMissing,
          status: missing.length ? "incompatible" : unknown.length ? "needs_information" : "compatible"};
      })
      .sort((a, b) => order[a.status] - order[b.status] || a.family.localeCompare(b.family) || a.name.localeCompare(b.name));
  }

  function taskKeys(catalogue) {
    return [...Object.keys(catalogue.tasks), "other"];
  }

  function questionKeys(catalogue, task) {
    const relevant = Object.values(catalogue.attacks).filter(spec => spec.tasks.includes(task));
    const required = new Set(relevant.flatMap(spec => [...spec.requires, ...spec.any_of.flat()]));
    for (const spec of relevant) {
      for (const dependencies of Object.values(spec.conditionalRequires || {})) {
        for (const key of dependencies) required.add(key);
      }
    }
    for (const key of [...required]) {
      for (const related of catalogue.facts[key].related) required.add(related);
    }
    return {
      resources: Object.keys(catalogue.facts).filter(key => required.has(key) && catalogue.facts[key].group === "resources"),
      signals: [...required].filter(key => catalogue.facts[key].group === "signals"),
    };
  }

  // Export the same decision rules used by the browser for offline verification.
  if (typeof module !== "undefined" && module.exports) module.exports = {evaluate, questionKeys, taskKeys, matchingWrapper};
  if (typeof document === "undefined") return;
  const root = document.getElementById("paname-guidance");
  const embedded = document.getElementById("paname-guidance-data");
  if (!root || !embedded) return;
  const catalogue = JSON.parse(embedded.textContent);
  const state = {task: null, backend: null, facts: {}, step: 0};
  const taskLabels = catalogue.taskLabels;
  // User-facing explanations, deliberately separate from implementation names.
  const facts = Object.fromEntries(Object.entries(catalogue.facts).map(([key, fact]) => [key, [fact.label, fact.help]]));
  facts.wrapper = ["A compatible wrapper for your task and tool"];

  function element(tag, text, className) {
    const node = document.createElement(tag);
    if (text !== undefined) node.textContent = text;
    if (className) node.className = className;
    return node;
  }
  function link(text, href) {
    const node = element("a", text);
    node.href = href;
    return node;
  }
  function families() { return ["mia", "reconstruction", "discoverable_extraction"]; }
  function steps() {
    const stages = ["task"];
    if (state.task === "other") return stages;
    const keys = questionKeys(catalogue, state.task);
    if (keys.resources.length) stages.push("resources");
    if (keys.signals.length) stages.push("signals");
    stages.push("backend");
    return stages;
  }
  function factPanel(keys) {
    const panel = element("div", undefined, "guide-facts");
    for (const key of keys) {
      const [title, help] = facts[key];
      const field = options(title, "fact-" + key, [[true, "Yes"], [false, "No"], [null, "I don't know"]],
        state.facts[key] ?? null, value => { state.facts[key] = value; });
      field.append(element("small", help));
      panel.append(field);
    }
    return panel;
  }
  function options(title, name, choices, value, onChange) {
    const field = element("fieldset");
    field.append(element("legend", title));
    const list = element("div", undefined, "guide-options");
    for (const [key, label, help] of choices) {
      const wrapper = element("label", undefined, "guide-option");
      const input = document.createElement("input");
      input.type = "radio"; input.name = name; input.value = String(key);
      input.checked = key === value;
      input.addEventListener("change", () => onChange(key));
      const copy = element("span", label);
      if (help) copy.append(element("small", help));
      wrapper.append(input, copy); list.append(wrapper);
    }
    field.append(list);
    return field;
  }
  function button(label, action, style) {
    const node = element("button", label, style);
    node.type = "button"; node.addEventListener("click", action);
    return node;
  }
  function selection(key, value) {
    state[key] = value;
    if (key === "task") { state.backend = null; state.facts = {}; }
    const next = root.querySelector(".guide-primary");
    if (next) next.disabled = false;
  }
  function repositoryLink(path, text) {
    const node = link(text, catalogue.repositoryBlobUrl + path + "?ref_type=heads");
    node.className = "guide-download";
    return node;
  }
  function resourceCard(example) {
    const card = element("article", undefined, "guide-card");
    const notebook = example.path.endsWith(".ipynb");
    const adapter = example.path.startsWith("src/");
    card.append(element("span", notebook ? "NOTEBOOK · FOLLOW STEP BY STEP" : adapter ? "MODEL ADAPTER · REFERENCE" : "PYTHON EXAMPLE · ADAPT TO YOUR DATA", "guide-tag"));
    if (adapter) card.append(element("p", "There is no complete walkthrough for this task here yet. This adapter is a reference for connecting your model."));
    card.append(element("h3", example.purpose));
    if (example.backend !== state.backend && state.backend !== "other") {
      card.append(element("p", "This example uses " + catalogue.backends[example.backend] + "; adapt its model-loading part to your setup."));
    }
    card.append(element("small", example.path));
    card.append(repositoryLink(example.path, notebook ? "View notebook on GitLab" : adapter ? "View adapter source on GitLab" : "View Python example on GitLab"));
    return card;
  }
  function attackCard(result) {
    const requirement = key => [key, ...(result.conditionalRequires?.[key] || [])]
      .map(item => facts[item]?.[0] || item).join(" AND ");
    const card = element("article", undefined, "guide-card");
    const tag = result.status === "compatible" ? "POSSIBLE WITH YOUR ANSWERS" :
      result.status === "incompatible" ? "UNAVAILABLE WITH THIS WRAPPER" : "CHECK BEFORE TRYING";
    card.append(element("span", tag, "guide-tag"));
    card.append(element("h3", result.name));
    card.append(element("p", result.brief || "An approach to explore with PANAME."));
    if (result.configuration) card.append(element("p", result.configuration));
    card.append(repositoryLink(result.source, "View extraction technique on GitLab"));
    if (result.wrapperMissing.length) {
      card.append(element("p", "The selected wrapper cannot provide the signals required by these questions:"));
      const list = element("ul");
      for (const group of result.wrapperMissing) {
        list.append(element("li", group.map(key => "(" + requirement(key) + ")").join(" OR ")));
      }
      card.append(list);
    }
    if (result.unknown.length) {
      const list = element("ul");
      card.append(element("p", "You still need to check:"));
      for (const group of result.unknown) {
        list.append(element("li", group.map(key => "(" + requirement(key) + ")").join(" OR ")));
      }
      card.append(list);
    }
    return card;
  }
  // Match both task and backend: a framework alone does not establish compatibility.
  function backendKeys() {
    return Object.keys(catalogue.backends);
  }

  function connection() {
    const wrapper = matchingWrapper(catalogue, state);
    root.append(element("p", "A wrapper connects your model to PANAME and exposes the signals used by extraction techniques."));
    if (wrapper) {
      const card = element("article", undefined, "guide-card");
      card.append(element("h3", wrapper.name));
      card.append(element("p", wrapper.outputs));
      card.append(repositoryLink("src/paname/signal_extraction/model_wrappers/" + wrapper.file, "View wrapper on GitLab"));
      root.append(card);
      root.append(element("p", "Check that the wrapper exposes the signals required by your chosen extraction technique with your model and data."));
    } else {
      root.append(element("p", "No ready-to-use wrapper is listed here for this task and backend. Follow the custom model notebook to connect your model and expose the required signals."));
    }
    root.append(repositoryLink(catalogue.customNotebook, "Tutorial: connect your own model"));
  }

  function examples() {
    const examples = catalogue.examples.filter(example => !example.path.startsWith("src/") && example.tasks.includes(state.task) &&
      example.families.some(family => families().includes(family)));
    examples.sort((a, b) => Number(b.backend === state.backend) - Number(a.backend === state.backend) ||
      Number(b.path.endsWith(".ipynb")) - Number(a.path.endsWith(".ipynb")));
    const selected = [];
    for (const example of examples) {
      if (selected.some(item => item.path === example.path)) continue;
      selected.push(example);
      if (selected.length === 2) break;
    }
    for (const example of selected) root.append(resourceCard(example));
    if (!selected.length) {
      root.append(element("p", "There is no matching walkthrough in this catalogue. The custom model notebook explains how to connect a new model to PANAME."));
      root.append(repositoryLink(catalogue.customNotebook, "View the custom model notebook on GitLab"));
    }
    root.append(element("p", "Start with the example's model and small dataset, then adapt it to your model and data. Read its first cells for any additional packages or model downloads."));
    root.append(link("Installation instructions", "installation.html"));
  }

  function approaches() {
    const recommendations = evaluate(catalogue, {...state, families: families()});
    const available = recommendations.filter(result => result.status !== "incompatible");
    available.sort((a, b) => Number(a.status !== "compatible") - Number(b.status !== "compatible") ||
      a.unknown.length - b.unknown.length || a.requires.length - b.requires.length);
    for (const result of available.slice(0, 3)) root.append(attackCard(result));
    if (!available.length) {
      root.append(element("p", "The catalogue does not identify a method for this task with your answers. This is not a conclusion about privacy: check the model outputs with the custom model notebook or explore the catalogue."));
    }
    if (available.length > 3) {
      const more = element("details");
      more.append(element("summary", "Other approaches to explore"));
      more.append(element("p", "These can need extra data, additional trained models or more queries."));
      for (const result of available.slice(3)) more.append(attackCard(result));
      root.append(more);
    }
    const blocked = recommendations.filter(result => result.tasks.includes(state.task) && result.wrapperMissing.length);
    if (blocked.length) {
      const details = element("details");
      details.append(element("summary", "Approaches unavailable with the selected wrapper"));
      details.append(element("p", "These approaches require signals this wrapper does not implement. Choose another wrapper or adapt one with the custom model tutorial."));
      for (const result of blocked) details.append(attackCard(result));
      root.append(details);
    }
    if (available.some(result => result.family === "reconstruction")) {
      root.append(element("p", "A generated candidate is not proof of a recovered training example. Check candidates against the actual training data when possible."));
    }
    if (available.some(result => result.family === "discoverable_extraction")) {
      root.append(link("Discoverable extraction: data and configuration", "discoverable_extraction.html"));
    }
    if (state.facts.shadow_training === true && state.facts.shadow_pool !== true) {
      root.append(element("p", "You can prepare shadow models, but the extraction techniques need a trained pool before they can run."));
      root.append(repositoryLink("examples/shadow_model_training_offline.py", "Tutorial: prepare shadow models"));
    }
    root.append(link("Learn how the approaches work", "theory.html"));
  }

  function results() {
    root.append(element("h2", "Your starting point"));
    root.append(element("p", catalogue.orientationNote));
    const summary = state.task === "other" ? "Your model needs a closer look." :
      taskLabels[state.task][0] + " · " + catalogue.backends[state.backend];
    root.append(element("p", summary));
    let section = 1;
    if (state.task !== "other") {
      root.append(element("h3", section++ + ". Explore an initial approach"));
      approaches();
    }
    root.append(element("h3", section++ + ". Connect your model"));
    connection();
    root.append(element("h3", section + ". Open an example"));
    examples();
  }

  function render(focus = true) {
    root.replaceChildren();
    const stages = steps();
    const total = stages.length;
    const complete = state.step >= total;
    const stage = stages[state.step];
    const stageLabels = {task: "YOUR MODEL", resources: "YOUR KNOWLEDGE AND RESOURCES", signals: "YOUR MODEL ACCESS", backend: "YOUR WRAPPER"};
    root.append(element("p", complete ? "READY TO EXPLORE" : "STEP " + (state.step + 1) + " · " + stageLabels[stage], "guide-progress"));
    const progress = document.createElement("progress");
    progress.max = total; progress.value = complete ? total : state.step;
    progress.setAttribute("aria-label", "Questionnaire progress"); root.append(progress);
    if (complete) results();
    else if (stage === "task") {
      root.append(element("h2", "What does your model do?"));
      root.append(element("p", catalogue.orientationNote));
      const supported = taskKeys(catalogue);
      root.append(options("Choose the closest task", "task", Object.entries(taskLabels)
        .filter(([key]) => supported.includes(key)).map(([key, labels]) => [key, ...labels]), state.task, value => selection("task", value)));
    } else if (stage === "backend") {
      root.append(element("h2", "How do you use the model?"));
      root.append(element("p", "Your task and tool select the PANAME wrapper. Its supported signals determine which extraction techniques can be suggested. If no wrapper is listed, compatibility remains to be checked."));
      const supported = backendKeys();
      const backends = Object.entries(catalogue.backends).filter(([key]) => key !== "other" && supported.includes(key));
      root.append(options("Choose your tool", "backend", [["other", "I don't know / another tool"], ...backends], state.backend, value => selection("backend", value)));
    } else {
      root.append(element("h2", stage === "resources" ? "What knowledge and resources do you have?" : "What can you obtain from your model?"));
      if (stage === "resources") {
        root.append(element("p", "These questions cover the functional prerequisites for running an attack. They do not cover the data and resources needed to evaluate its performance."));
      }
      root.append(element("p", "Answer yes, no, or I don't know. Unknown answers remain points to check."));
      root.append(factPanel(questionKeys(catalogue, state.task)[stage]));
    }

    const nav = element("div", undefined, "guide-nav");
    if (state.step > 0) nav.append(button("Back", () => { state.step = complete ? total - 1 : state.step - 1; render(); }));
    if (!complete) {
      const next = button(state.step + 1 >= total ? "See my starting point" : "Continue", () => {
        state.step += 1;
        render();
      }, "guide-primary");
      next.disabled = (stage === "task" && !taskKeys(catalogue).includes(state.task)) ||
        (stage === "backend" && !backendKeys().includes(state.backend));
      nav.append(next);
    }
    if (state.step > 0) nav.append(button("Start again", () => {
      Object.assign(state, {task: null, backend: null, facts: {}, step: 0}); render();
    }, "guide-restart"));
    root.append(nav);
    const title = root.querySelector("h2");
    if (title) { title.tabIndex = -1; if (focus) title.focus({preventScroll: true}); }
  }
  render(false);
})();
