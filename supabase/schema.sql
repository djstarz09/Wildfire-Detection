-- Run in Supabase SQL Editor. Auth users are managed by Supabase Auth.
create extension if not exists pgcrypto;

create table if not exists public.assessments (
  id uuid primary key default gen_random_uuid(),
  user_id uuid not null references auth.users(id) on delete cascade,
  file_name text not null,
  image_path text not null,
  prediction text not null check (prediction in ('fire','no_fire')),
  confidence double precision not null check (confidence >= 0 and confidence <= 1),
  risk_level text not null,
  model_name text not null,
  assessment text,
  created_at timestamptz not null default now()
);
create index if not exists assessments_user_created_idx
  on public.assessments(user_id, created_at desc);

alter table public.assessments enable row level security;
drop policy if exists "Read own assessments" on public.assessments;
create policy "Read own assessments" on public.assessments
  for select to authenticated using (auth.uid() = user_id);
drop policy if exists "Insert own assessments" on public.assessments;
create policy "Insert own assessments" on public.assessments
  for insert to authenticated with check (auth.uid() = user_id);
drop policy if exists "Delete own assessments" on public.assessments;
create policy "Delete own assessments" on public.assessments
  for delete to authenticated using (auth.uid() = user_id);

insert into storage.buckets (id, name, public, file_size_limit, allowed_mime_types)
values ('wildfire-uploads','wildfire-uploads',false,10485760,array['image/jpeg','image/png','image/webp'])
on conflict (id) do update set public=false, file_size_limit=10485760,
  allowed_mime_types=array['image/jpeg','image/png','image/webp'];

drop policy if exists "Upload own wildfire images" on storage.objects;
create policy "Upload own wildfire images" on storage.objects
for insert to authenticated with check (
  bucket_id = 'wildfire-uploads' and (storage.foldername(name))[1] = auth.uid()::text
);
drop policy if exists "Read own wildfire images" on storage.objects;
create policy "Read own wildfire images" on storage.objects
for select to authenticated using (
  bucket_id = 'wildfire-uploads' and (storage.foldername(name))[1] = auth.uid()::text
);
drop policy if exists "Delete own wildfire images" on storage.objects;
create policy "Delete own wildfire images" on storage.objects
for delete to authenticated using (
  bucket_id = 'wildfire-uploads' and (storage.foldername(name))[1] = auth.uid()::text
);
