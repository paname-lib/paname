<template>
  <div class="abs-br mb-9 mr-2 flex">
    <a :href="fullRepoUrl()" target="_blank" alt="Forge repo" title="Forge repo"
     class="text-2xl slidev-icon-btn opacity-80 !border-none !hover:text-orange">
      <logos-gitlab />
    </a>
  </div>
</template>

<script setup lang="ts">
  const props = defineProps<{
  	project: string
  }>();
  let fullRepoUrl = () => "https://forge.peren.fr/peren/" + (props.project || "");
</script>
