<template>
  <div class="abs-tl mt-18 ml-5 flex">
      <img :width="width" src="https://upload.wikimedia.org/wikipedia/fr/archive/2/22/20201007205302%21Republique-francaise-logo.svg"/>
  </div>
</template>

<script setup lang="ts">
	const props = defineProps<{
		width: bigint
	}>();
</script>
