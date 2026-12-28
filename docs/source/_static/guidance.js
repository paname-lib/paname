/* SPDX-FileCopyrightText: 2026 PANAME Consortium (ANSSI, CNIL, Inria and PEReN)
 *
 * SPDX-License-Identifier: MIT
 */
(() => {
  "use strict";

  // Prerequisites and task restrictions come from the documentation's TOML catalogue.
  // Preserve its three states: unknown answers never establish compatibility.
  function matchingWrapper(catalogue, profile) {
    return catalogue.wrappers.find(item => item.backend === profile.backend && item.tasks.includes(profile.task));
  }

  const FAMILIES = ["mia", "reconstruction", "discoverable_extraction"];

  function exampleCandidates(catalogue, task) {
    return catalogue.examples.filter(example => example.tasks.includes(task) &&
      example.families.some(family => FAMILIES.includes(family)));
  }

  function evaluate(catalogue, profile) {
    const order = {compatible: 0, needs_information: 1, incompatible: 2};
    const approachOrder = {signal_mia: 0, learned_mia: 1, extraction: 2};
    const wrapper = matchingWrapper(catalogue, profile);
    const rawAnswer = key => {
      const fact = catalogue.facts[key];
      if (fact.showIf && profile.facts[fact.showIf] !== true) {
        return profile.facts[fact.showIf] === false ? false : undefined;
      }
      return wrapper && fact.wrapperMethods?.length && !wrapper.signals.includes(key)
        ? false : profile.facts[key];
    };
    return Object.entries(catalogue.attacks)
      .filter(([, spec]) => profile.families.includes(spec.family))
      .filter(([, spec]) => !spec.showIf || profile.facts[spec.showIf] === true)
      .map(([name, spec]) => {
        const dependencies = key => [key, ...(spec.conditionalRequires?.[key] || [])];
        const answer = key => {
          const values = dependencies(key).map(rawAnswer);
          return values.includes(false) ? false : values.every(value => value === true) ? true : undefined;
        };
        const unsupported = key => dependencies(key).some(item =>
          catalogue.facts[item].wrapperMethods?.length && !wrapper.signals.includes(item));
        const missing = [], unknown = [], wrapperMissing = [], requirements = [];
        if (!spec.tasks.includes(profile.task)) missing.push("task");
        const groups = [...spec.requires.map(key => [key]), ...spec.any_of];
        for (const group of groups) {
          if (wrapper && group.every(unsupported)) {
            wrapperMissing.push(group);
          }
          const status = group.some(key => answer(key) === true) ? "validated" :
            group.every(key => answer(key) === false) ? "not_validated" : "to_check";
          requirements.push({keys: group, status});
          if (status === "validated") continue;
          (status === "not_validated" ? missing : unknown).push(group);
        }
        if (!wrapper && groups.some(group => group.every(key => catalogue.facts[key].wrapperMethods?.length))) {
          unknown.push(["wrapper"]);
          requirements.push({keys: ["wrapper"], status: "to_check"});
        }
        return {name, ...spec, missing, unknown, wrapperMissing, requirements,
          status: missing.length ? "incompatible" : unknown.length ? "needs_information" : "compatible"};
      })
      .sort((a, b) => order[a.status] - order[b.status] ||
        approachOrder[a.approach] - approachOrder[b.approach] || a.cost - b.cost ||
        a.missing.length - b.missing.length || a.unknown.length - b.unknown.length ||
        a.family.localeCompare(b.family) || a.name.localeCompare(b.name));
  }

  function taskKeys(catalogue, backend) {
    return Object.keys(catalogue.tasks).filter(task => !backend || backend === "other" ||
      matchingWrapper(catalogue, {task, backend}));
  }

  function questionKeys(catalogue, task, answers = {}, backend) {
    const wrapper = matchingWrapper(catalogue, {task, backend});
    const supported = key => !wrapper || !catalogue.facts[key].wrapperMethods?.length || wrapper.signals.includes(key);
    const dependencies = (spec, key) => [key, ...(spec.conditionalRequires?.[key] || [])];
    const usable = (spec, key) => dependencies(spec, key).every(supported);
    const relevant = Object.values(catalogue.attacks).filter(spec => spec.tasks.includes(task) &&
      spec.requires.every(key => usable(spec, key)) && spec.any_of.every(group => group.some(key => usable(spec, key))));
    const required = new Set();
    for (const spec of relevant) {
      for (const key of [...spec.requires, ...spec.any_of.flat()].filter(key => usable(spec, key))) {
        for (const item of dependencies(spec, key)) required.add(item);
      }
    }
    for (const key of [...required]) {
      for (const related of catalogue.facts[key].related.filter(supported)) required.add(related);
    }
    for (const key of [...required]) {
      const parent = catalogue.facts[key].showIf;
      if (parent) required.add(parent);
    }
    const visible = key => required.has(key) &&
      (!catalogue.facts[key].showIf || answers[catalogue.facts[key].showIf] === true);
    return {
      resources: Object.keys(catalogue.facts).filter(key => visible(key) && catalogue.facts[key].group === "resources"),
      signals: [...required].filter(key => visible(key) && catalogue.facts[key].group === "signals"),
    };
  }

  // Export the same decision rules used by the browser for offline verification.
  if (typeof module !== "undefined" && module.exports) {
    module.exports = {evaluate, questionKeys, taskKeys, matchingWrapper, exampleCandidates};
  }
  if (typeof document === "undefined") return;

  // The build language comes from <html lang> (Sphinx sets it from conf.py).
  const lang = (document.documentElement.lang || "en").split("-")[0];
  // User-facing questionnaire strings, kept out of the decision engine above.
  const STRINGS = {
    en: {
      yes: "Yes", no: "No", dontknow: "I don't know",
      wrapper_fact: "A compatible wrapper for your task and tool",
      tag_notebook: "NOTEBOOK · FOLLOW STEP BY STEP",
      tag_adapter: "MODEL ADAPTER · REFERENCE",
      tag_example: "PYTHON EXAMPLE · ADAPT TO YOUR DATA",
      adapter_note: "There is no complete walkthrough for this task here yet. This adapter is a reference for connecting your model.",
      example_other_backend: "This example uses {x}; adapt its model-loading part to your setup.",
      view_notebook: "View notebook on GitHub",
      view_adapter: "View adapter source on GitHub",
      view_example: "View Python example on GitHub",
      default_brief: "An approach to explore with PANAME.",
      cost_label: "Computational cost: ",
      req_validated: "Validated", req_to_check: "To check", req_not_validated: "Not validated",
      wrapper_missing_signal: "The selected wrapper does not provide this signal.",
      view_api: "View API reference",
      stage_task: "YOUR MODEL", stage_resources: "YOUR KNOWLEDGE AND RESOURCES",
      stage_signals: "YOUR MODEL ACCESS", stage_backend: "YOUR WRAPPER",
      ready: "READY TO EXPLORE", step: "STEP {n}",
      progress_aria: "Questionnaire progress",
      h_task: "Your model's task",
      task_other_hint: "Choose your task. You will need to check which signals your custom wrapper can expose.",
      task_hint: "These tasks have a PANAME wrapper for {x}. Your choice determines the capabilities and resources asked about next.",
      choose_task: "Choose the closest task",
      h_backend: "Your wrapper / tool for using the model",
      backend_hint: "A PANAME wrapper connects your model and exposes its outputs. Start with your tool: its wrappers determine the tasks, capabilities and resources asked about next. Choose 'I don't know / another tool' for a custom wrapper or if you are unsure.",
      choose_backend: "Choose your tool",
      backend_other: "I don't know / another tool",
      h_resources: "Your knowledge and resources", h_signals: "Your model's capabilities",
      resources_hint: "These statements cover the functional prerequisites for running an attack. They do not cover the data and resources needed to evaluate its performance.",
      selected_wrapper: "Selected wrapper: {name}. {outputs}",
      answer_hint: "Answer yes, no, or I don't know.",
      connection_intro: "A wrapper connects your model to PANAME and exposes the signals used by extraction techniques.",
      view_wrapper: "View wrapper on GitHub",
      connection_check: "Check that the wrapper exposes the signals required by your chosen extraction technique with your model and data.",
      connection_none: "No ready-to-use wrapper is listed here for this task and backend. Follow the custom model notebook to connect your model and expose the required signals.",
      tutorial_custom: "Tutorial: connect your own model",
      h_results: "Suggested approaches for your use case",
      examples_none: "There is no matching walkthrough in this catalogue. The custom model notebook explains how to connect a new model to PANAME.",
      view_custom_notebook: "View the custom model notebook on GitHub",
      examples_adapt: "Start with the example's model and small dataset, then adapt it to your model and data. Read its first cells for any additional packages or model downloads.",
      installation_link: "Installation instructions",
      approaches_intro: "Within each compatibility level, start with MIAs that score signals without training an attack classifier. These are ordered by the qualitative computational costs described in their API documentation. Learned classifiers and extraction approaches follow. This order does not rank attack effectiveness.",
      no_method: "The catalogue does not identify a method for this task with your answers. This is not a conclusion about privacy: check the model outputs with the custom model notebook or explore the catalogue.",
      more_summary: "Extraction tests you could try after you have tried the above",
      more_body: "After trying the approaches above, you can explore these additional extraction tests. They may require extra data, additional trained models or more queries.",
      blocked_summary: "Approaches with unmet requirements",
      blocked_body: "These approaches have prerequisites that are not met by your answers or the selected wrapper. Review the requirements marked 'Not validated' before trying them.",
      recon_caveat: "A generated candidate is not proof of a recovered training example. Check candidates against the actual training data when possible.",
      de_link: "Discoverable extraction: data and configuration",
      shadow_pool_hint: "You can prepare shadow models, but the extraction techniques need a trained pool before they can run.",
      tutorial_shadow: "Tutorial: prepare shadow models",
      theory_link: "Learn how the approaches work",
      step_explore: "Explore an initial approach", step_connect: "Connect your model", step_open_example: "Open an example",
      nav_back: "Back", nav_continue: "Continue", nav_see_results: "See suggested approaches", nav_restart: "Start again",
    },
    fr: {
      yes: "Oui", no: "Non", dontknow: "Je ne sais pas",
      wrapper_fact: "Un wrapper compatible avec votre tâche et votre outil",
      tag_notebook: "NOTEBOOK · À SUIVRE ÉTAPE PAR ÉTAPE",
      tag_adapter: "ADAPTATEUR DE MODÈLE · RÉFÉRENCE",
      tag_example: "EXEMPLE PYTHON · À ADAPTER À VOS DONNÉES",
      adapter_note: "Il n'existe pas encore de parcours complet pour cette tâche ici. Cet adaptateur est une référence pour connecter votre modèle.",
      example_other_backend: "Cet exemple utilise {x} ; adaptez sa partie de chargement du modèle à votre configuration.",
      view_notebook: "Voir le notebook sur GitHub",
      view_adapter: "Voir le source de l'adaptateur sur GitHub",
      view_example: "Voir l'exemple Python sur GitHub",
      default_brief: "Une approche à explorer avec PANAME.",
      cost_label: "Coût computationnel : ",
      req_validated: "Validé", req_to_check: "À vérifier", req_not_validated: "Non validé",
      wrapper_missing_signal: "Le wrapper sélectionné ne fournit pas ce signal.",
      view_api: "Voir la référence de l'API",
      stage_task: "VOTRE MODÈLE", stage_resources: "VOS CONNAISSANCES ET RESSOURCES",
      stage_signals: "VOTRE ACCÈS AU MODÈLE", stage_backend: "VOTRE WRAPPER",
      ready: "PRÊT À EXPLORER", step: "ÉTAPE {n}",
      progress_aria: "Progression du questionnaire",
      h_task: "La tâche de votre modèle",
      task_other_hint: "Choisissez votre tâche. Il faudra vérifier quels signaux votre wrapper personnalisé peut exposer.",
      task_hint: "Ces tâches ont un wrapper PANAME pour {x}. Votre choix détermine les capacités et ressources demandées ensuite.",
      choose_task: "Choisissez la tâche la plus proche",
      h_backend: "Votre wrapper / outil pour utiliser le modèle",
      backend_hint: "Un wrapper PANAME connecte votre modèle et expose ses sorties. Commencez par votre outil : ses wrappers déterminent les tâches, capacités et ressources demandées ensuite. Choisissez « Je ne sais pas / autre outil » pour un wrapper personnalisé ou si vous hésitez.",
      choose_backend: "Choisissez votre outil",
      backend_other: "Je ne sais pas / autre outil",
      h_resources: "Vos connaissances et ressources", h_signals: "Les capacités de votre modèle",
      resources_hint: "Ces énoncés couvrent les prérequis fonctionnels pour mener une attaque. Ils ne couvrent pas les données et ressources nécessaires pour évaluer sa performance.",
      selected_wrapper: "Wrapper sélectionné : {name}. {outputs}",
      answer_hint: "Répondez oui, non, ou je ne sais pas.",
      connection_intro: "Un wrapper connecte votre modèle à PANAME et expose les signaux utilisés par les techniques d'extraction.",
      view_wrapper: "Voir le wrapper sur GitHub",
      connection_check: "Vérifiez que le wrapper expose les signaux requis par la technique d'extraction choisie avec votre modèle et vos données.",
      connection_none: "Aucun wrapper prêt à l'emploi n'est listé ici pour cette tâche et ce backend. Suivez le notebook modèle personnalisé pour connecter votre modèle et exposer les signaux requis.",
      tutorial_custom: "Tutoriel : connecter votre propre modèle",
      h_results: "Approches suggérées pour votre cas d'usage",
      examples_none: "Aucun parcours correspondant dans ce catalogue. Le notebook modèle personnalisé explique comment connecter un nouveau modèle à PANAME.",
      view_custom_notebook: "Voir le notebook modèle personnalisé sur GitHub",
      examples_adapt: "Commencez par le modèle et le petit dataset de l'exemple, puis adaptez-les à votre modèle et vos données. Lisez ses premières cellules pour d'éventuels paquets ou téléchargements de modèles.",
      installation_link: "Instructions d'installation",
      approaches_intro: "Au sein de chaque niveau de compatibilité, commencez par les MIA qui scorent des signaux sans entraîner de classifieur d'attaque. Elles sont ordonnées selon les coûts computationnels qualitatifs décrits dans leur documentation API. Suivent les classifieurs appris et les approches d'extraction. Cet ordre ne classe pas l'efficacité des attaques.",
      no_method: "Le catalogue n'identifie pas de méthode pour cette tâche avec vos réponses. Ce n'est pas une conclusion sur la confidentialité : vérifiez les sorties du modèle avec le notebook modèle personnalisé ou explorez le catalogue.",
      more_summary: "Tests d'extraction que vous pouvez essayer après ceux-ci",
      more_body: "Après avoir essayé les approches ci-dessus, vous pouvez explorer ces tests d'extraction supplémentaires. Ils peuvent exiger des données supplémentaires, des modèles entraînés additionnels ou plus de requêtes.",
      blocked_summary: "Approches dont les prérequis ne sont pas remplis",
      blocked_body: "Ces approches ont des prérequis non satisfaits par vos réponses ou par le wrapper sélectionné. Relisez les exigences marquées « Non validé » avant de les essayer.",
      recon_caveat: "Un candidat généré n'est pas la preuve d'un exemple d'entraînement retrouvé. Vérifiez les candidats sur les données d'entraînement réelles lorsque c'est possible.",
      de_link: "Extraction découvrable : données et configuration",
      shadow_pool_hint: "Vous pouvez préparer des shadow models, mais les techniques d'extraction ont besoin d'un pool entraîné avant de pouvoir s'exécuter.",
      tutorial_shadow: "Tutoriel : préparer des shadow models",
      theory_link: "Comprendre comment fonctionnent les approches",
      step_explore: "Explorer une approche initiale", step_connect: "Connecter votre modèle", step_open_example: "Ouvrir un exemple",
      nav_back: "Retour", nav_continue: "Continuer", nav_see_results: "Voir les approches suggérées", nav_restart: "Recommencer",
    },
  };
  const t = STRINGS[lang] || STRINGS.en;

  const root = document.getElementById("paname-guidance");
  const embedded = document.getElementById("paname-guidance-data");
  if (!root || !embedded) return;
  const embeddedCatalogues = JSON.parse(embedded.textContent);
  const catalogue = embeddedCatalogues[lang] || embeddedCatalogues.en;
  const state = {task: null, backend: null, facts: {}, step: 0};
  const taskLabels = catalogue.taskLabels;
  // User-facing explanations, deliberately separate from implementation names.
  const facts = Object.fromEntries(Object.entries(catalogue.facts).map(([key, fact]) => [key, [fact.label, fact.help]]));
  facts.wrapper = [t.wrapper_fact];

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
  function families() { return FAMILIES; }
  function steps() {
    const stages = ["backend", "task"];
    const keys = questionKeys(catalogue, state.task, state.facts, state.backend);
    if (keys.resources.length) stages.push("resources");
    if (keys.signals.length) stages.push("signals");
    return stages;
  }
  function factPanel(keys) {
    const panel = element("div", undefined, "guide-facts");
    for (const key of keys) {
      const [title, help] = facts[key];
      const field = options(title, "fact-" + key, [[true, t.yes], [false, t.no], [null, t.dontknow]],
        state.facts[key] ?? null, value => {
          state.facts[key] = value;
          if (Object.values(catalogue.facts).some(fact => fact.showIf === key)) {
            render();
            root.querySelector(`[name="fact-${key}"]:checked`).focus();
          }
        });
      field.querySelector("legend").append(element("small", help));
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
    if (state[key] !== value) {
      if (key === "backend") state.task = null;
      state.facts = {};
    }
    state[key] = value;
    render();
    root.querySelector(`[name="${key}"]:checked`).focus();
  }
  function repositoryLink(path, text) {
    const node = link(text, catalogue.repositoryBlobUrl + path);
    node.className = "guide-download";
    return node;
  }
  function resourceCard(example) {
    const card = element("article", undefined, "guide-card");
    const notebook = example.path.endsWith(".ipynb");
    const adapter = example.path.startsWith("src/");
    card.append(element("span", notebook ? t.tag_notebook : adapter ? t.tag_adapter : t.tag_example, "guide-tag"));
    if (adapter) card.append(element("p", t.adapter_note));
    card.append(element("h4", example.purpose));
    if (example.backend !== state.backend && state.backend !== "other") {
      card.append(element("p", t.example_other_backend.replace("{x}", catalogue.backends[example.backend])));
    }
    card.append(element("small", example.path));
    card.append(repositoryLink(example.path, notebook ? t.view_notebook : adapter ? t.view_adapter : t.view_example));
    return card;
  }
  function attackCard(result) {
    const requirement = key => [key, ...(result.conditionalRequires?.[key] || [])]
      .map(item => facts[item]?.[0] || item).join(" AND ");
    const card = element("article", undefined, "guide-card");
    card.append(element("h4", result.name));
    card.append(element("p", result.brief || t.default_brief));
    card.append(element("p", t.cost_label + result.computation));
    const statuses = {validated: ["✓", t.req_validated], to_check: ["?", t.req_to_check], not_validated: ["✗", t.req_not_validated]};
    const list = element("ul", undefined, "guide-requirements");
    for (const item of result.requirements) {
      const [symbol, label] = statuses[item.status];
      const row = element("li", undefined, "guide-requirement guide-requirement-" + item.status);
      const icon = element("span", symbol, "guide-requirement-icon");
      icon.setAttribute("aria-hidden", "true");
      const text = item.keys.map(key => "(" + requirement(key) + ")").join(" OR ");
      const copy = element("span", label + ": " + text);
      if (result.wrapperMissing.some(group => group === item.keys)) {
        copy.append(element("small", t.wrapper_missing_signal));
      }
      row.append(icon, copy);
      list.append(row);
    }
    card.append(list);
    if (result.configuration) card.append(element("p", result.configuration));
    const reference = link(t.view_api, result.apiReference);
    reference.className = "guide-download";
    card.append(reference);
    return card;
  }
  // Match both task and backend: a framework alone does not establish compatibility.
  function backendKeys() {
    return Object.keys(catalogue.backends);
  }

  function connection(target) {
    const wrapper = matchingWrapper(catalogue, state);
    target.append(element("p", t.connection_intro));
    if (wrapper) {
      const card = element("article", undefined, "guide-card");
      card.append(element("h4", wrapper.name));
      card.append(element("p", wrapper.outputs));
      card.append(repositoryLink("src/paname/signal_extraction/model_wrappers/" + wrapper.file, t.view_wrapper));
      target.append(card);
      target.append(element("p", t.connection_check));
    } else {
      target.append(element("p", t.connection_none));
    }
    target.append(repositoryLink(catalogue.customNotebook, t.tutorial_custom));
  }

  function examples(target) {
    const examples = exampleCandidates(catalogue, state.task);
    examples.sort((a, b) => Number(b.backend === state.backend) - Number(a.backend === state.backend) ||
      Number(b.path.endsWith(".ipynb")) - Number(a.path.endsWith(".ipynb")));
    const selected = [];
    for (const example of examples) {
      if (selected.some(item => item.path === example.path)) continue;
      selected.push(example);
      if (selected.length === 2) break;
    }
    for (const example of selected) target.append(resourceCard(example));
    if (!selected.length) {
      target.append(element("p", t.examples_none));
      target.append(repositoryLink(catalogue.customNotebook, t.view_custom_notebook));
    }
    target.append(element("p", t.examples_adapt));
    target.append(link(t.installation_link, "installation.html"));
  }

  function approaches(target) {
    target.append(element("p", t.approaches_intro));
    const recommendations = evaluate(catalogue, {...state, families: families()});
    const available = recommendations.filter(result => result.status !== "incompatible");
    for (const result of available.slice(0, 3)) target.append(attackCard(result));
    if (!available.length) {
      target.append(element("p", t.no_method));
    }
    if (available.length > 3) {
      const more = element("details");
      more.append(element("summary", t.more_summary));
      more.append(element("p", t.more_body));
      for (const result of available.slice(3)) more.append(attackCard(result));
      target.append(more);
    }
    const blocked = recommendations.filter(result => result.tasks.includes(state.task) && result.status === "incompatible");
    if (blocked.length) {
      const details = element("details");
      details.append(element("summary", t.blocked_summary));
      details.append(element("p", t.blocked_body));
      for (const result of blocked) details.append(attackCard(result));
      target.append(details);
    }
    if (available.some(result => result.family === "reconstruction")) {
      target.append(element("p", t.recon_caveat));
    }
    if (available.some(result => result.family === "discoverable_extraction")) {
      target.append(link(t.de_link, "discoverable_extraction.html"));
    }
    if (state.facts.shadow_training === true && state.facts.shadow_pool !== true) {
      target.append(element("p", t.shadow_pool_hint));
      target.append(repositoryLink("examples/others/shadow_model_training_offline.py", t.tutorial_shadow));
    }
    target.append(link(t.theory_link, "theory.html"));
  }

  function results() {
    root.append(element("h2", t.h_results));
    root.append(element("p", catalogue.orientationNote));
    const summary = taskLabels[state.task][0] + " · " + catalogue.backends[state.backend];
    root.append(element("p", summary));
    const steps = [
      [t.step_explore, approaches],
      [t.step_connect, connection],
      [t.step_open_example, examples],
    ];
    steps.forEach(([title, content], index) => {
      const section = element("section", undefined, "guide-result-step");
      const heading = element("h3", undefined, "guide-step-title");
      heading.id = "guide-result-step-" + (index + 1);
      section.setAttribute("aria-labelledby", heading.id);
      heading.append(element("span", String(index + 1), "guide-step-number"), element("span", title));
      section.append(heading);
      content(section);
      root.append(section);
    });
  }

  function render(focus = true) {
    root.replaceChildren();
    const stages = steps();
    const total = stages.length;
    const complete = state.step >= total;
    const stage = stages[state.step];
    const stageLabels = {task: t.stage_task, resources: t.stage_resources, signals: t.stage_signals, backend: t.stage_backend};
    root.append(element("p", complete ? t.ready : t.step.replace("{n}", String(state.step + 1)) + " · " + stageLabels[stage], "guide-progress"));
    const progress = document.createElement("progress");
    progress.max = total; progress.value = complete ? total : state.step;
    progress.setAttribute("aria-label", t.progress_aria); root.append(progress);
    if (complete) results();
    else if (stage === "task") {
      root.append(element("h2", t.h_task));
      root.append(element("p", catalogue.orientationNote));
      root.append(element("p", state.backend === "other"
        ? t.task_other_hint
        : t.task_hint.replace("{x}", catalogue.backends[state.backend])));
      const supported = taskKeys(catalogue, state.backend);
      root.append(options(t.choose_task, "task", Object.entries(taskLabels)
        .filter(([key]) => supported.includes(key)).map(([key, labels]) => [key, ...labels]), state.task, value => selection("task", value)));
    } else if (stage === "backend") {
      root.append(element("h2", t.h_backend));
      root.append(element("p", t.backend_hint));
      const supported = backendKeys();
      const backends = Object.entries(catalogue.backends).filter(([key]) => key !== "other" && supported.includes(key));
      root.append(options(t.choose_backend, "backend", [["other", t.backend_other], ...backends], state.backend, value => selection("backend", value)));
    } else {
      root.append(element("h2", stage === "resources" ? t.h_resources : t.h_signals));
      if (stage === "resources") {
        root.append(element("p", t.resources_hint));
      }
      const wrapper = matchingWrapper(catalogue, state);
      if (wrapper) {
        root.append(element("p", t.selected_wrapper.replace("{name}", wrapper.name).replace("{outputs}", wrapper.outputs)));
      }
      root.append(element("p", t.answer_hint));
      root.append(factPanel(questionKeys(catalogue, state.task, state.facts, state.backend)[stage]));
    }

    const nav = element("div", undefined, "guide-nav");
    if (state.step > 0) nav.append(button(t.nav_back, () => { state.step = complete ? total - 1 : state.step - 1; render(); }));
    if (!complete) {
      const next = button(state.step + 1 >= total ? t.nav_see_results : t.nav_continue, () => {
        state.step += 1;
        render();
      }, "guide-primary");
      next.disabled = (stage === "task" && !taskKeys(catalogue, state.backend).includes(state.task)) ||
        (stage === "backend" && !backendKeys().includes(state.backend));
      nav.append(next);
    }
    if (state.step > 0) nav.append(button(t.nav_restart, () => {
      Object.assign(state, {task: null, backend: null, facts: {}, step: 0}); render();
    }, "guide-restart"));
    root.append(nav);
    const title = root.querySelector("h2");
    if (title) { title.tabIndex = -1; if (focus) title.focus({preventScroll: true}); }
  }
  render(false);
})();
